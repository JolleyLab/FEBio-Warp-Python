"""Generate the small FEBio inputs used as verification cases.

FEBio 4.0 input files for features the FEBio test suite covers thinly for
the valve and device applications (see docs/design/verification.md). Every
one is synthetic: generated geometry, with parameter values taken from the
FEBio test suite or from the published valve model in this repository. Each
is an ordinary FEBio input file, so it can also be offered to the FEBio team
for the suite.

Usage::

    python references/small_problems/generate.py     # writes inputs/*.feb

Groups:

``mp_*``  Material point. One hex8 element with every node driven by FEBio's
          "prescribed deformation" boundary condition, x = F X, scaled by a
          ramp. The deformation is uniform, so FEBio's element log variables
          (averages over integration points) are point values.
          Logged: F (9), Cauchy stress (6), spatial tangent (21).
``ch_*``  Chords: one nonlinear spring taken through slack, tension and back;
          and a block held by four chords from one fixed point, with the
          chords as trusses and as springs of FEBio's three spring types.
``bk_*``  Small solid problems: a three-field HGO block, a damped block, a
          block whose modulus follows a load curve, a contact potential
          patch, and a ring crimped in a tube.
``sh_*``  Shell problems: a Lee-Sacks patch under pressure and self-contact
          of a folded strip.

FEBio input format: https://help.febio.org/docs/FEBioUser-4-7/UM47-Chapter-3.html
"""

from __future__ import annotations

import re
import inspect
import itertools
import json
import math
from pathlib import Path

OUT = Path(__file__).parent / "inputs"

# --------------------------------------------------------------------------
# Materials. Names are FEBio type strings. Parameter values and their source.
# --------------------------------------------------------------------------
MATERIALS = {
    # Valve leaflet values of the mitral model in
    # references/febio/originals/cardiofem/valve_pressurization (kPa, mm).
    # tangent_scale is left at its default of 1 so the logged tangent is the
    # true one; the valve model sets it to 10 as a solver aid.
    "lee_sacks": (
        "isotropic Lee-Sacks",
        {"density": 1.04e-6, "c0": 200, "c1": 2968.4, "c2": 0.2661, "k": 5000},
        "",
    ),
    # FEBio suite co62 (contact potential problem).
    "neo_hookean": ("neo-Hookean", {"density": 1, "E": 1, "v": 0.3}, ""),
    # Chordae as trusses: the modulus of Mangine, Laurence et al.
    # (arXiv 2411.09599), 150 MPa, in the units of the valve models (mm, N,
    # MPa). The area, 1 mm^2 in that paper for the mitral valve, is a setting
    # of the truss domain and not of the material.
    "chord_truss": ("linear truss", {"density": 1.04e-6, "E": 150}, ""),
    # FEBio suite ma34 (uncoupled HGO).
    "hgo_uncoupled": (
        "Holzapfel-Gasser-Ogden",
        {
            "density": 1,
            "k": 100,
            "c": 0.00764,
            "k1": 0.9966,
            "k2": 524.6,
            "kappa": 0.226,
            "gamma": 49.98,
        },
        '<mat_axis type="vector"><a>1,0,0</a><d>0,1,0</d></mat_axis>',
    ),
    # Same fiber parameters with the coupled form FEBio-Warp implements.
    "hgo_unconstrained": (
        "HGO unconstrained",
        {
            "density": 1,
            "c": 0.00764,
            "k1": 0.9966,
            "k2": 524.6,
            "kappa": 0.226,
            "gamma": 49.98,
            "k": 100,
        },
        '<mat_axis type="vector"><a>1,0,0</a><d>0,1,0</d></mat_axis>',
    ),
    # The two HGO forms again with material axes away from the global frame, so
    # that the construction of the axes from a and d is part of the comparison.
    "hgo_uncoupled_rotated": (
        "Holzapfel-Gasser-Ogden",
        {
            "density": 1,
            "k": 100,
            "c": 0.00764,
            "k1": 0.9966,
            "k2": 524.6,
            "kappa": 0.226,
            "gamma": 49.98,
        },
        '<mat_axis type="vector"><a>1,2,0.5</a><d>-1,0.3,2</d></mat_axis>',
    ),
    "hgo_unconstrained_rotated": (
        "HGO unconstrained",
        {
            "density": 1,
            "c": 0.00764,
            "k1": 0.9966,
            "k2": 524.6,
            "kappa": 0.226,
            "gamma": 49.98,
            "k": 100,
        },
        '<mat_axis type="vector"><a>1,2,0.5</a><d>-1,0.3,2</d></mat_axis>',
    ),
    # Device frame of the published TPVR model (Zelonis et al., Table 1; kPa, mm).
    "isotropic_elastic": (
        "isotropic elastic",
        {"density": 6.45e-6, "E": 4.0e7, "v": 0.33},
        "",
    ),
    # Ogden with three of its six terms, one with a negative exponent, so
    # that FEBio's defaults for the terms left out (c = 0, m = 1) are part
    # of the comparison. Values of the order of a soft silicone (kPa); they
    # are not a fit to data. The suite has six inputs of "Ogden" and four of
    # "Ogden unconstrained", none at a material point.
    "ogden_uncoupled": (
        "Ogden",
        {"density": 1, "k": 5000, "c1": 50, "m1": 2, "c2": 5, "m2": 6, "c3": -10, "m3": -2},
        "",
    ),
    "ogden_unconstrained": (
        "Ogden unconstrained",
        {"density": 1, "cp": 1000, "c1": 50, "m1": 2, "c2": 5, "m2": 6, "c3": -10, "m3": -2},
        "",
    ),
    # Fung orthotropic, uncoupled and compressible, with three different
    # moduli and material axes away from the global frame (kPa; of the
    # order of a planar soft tissue, not a fit to data). The suite has one
    # input of each.
    "fung_orthotropic": (
        "Fung orthotropic",
        {"density": 1, "E1": 600, "E2": 300, "E3": 150, "G12": 100, "G23": 60, "G31": 80,
         "v12": 0.3, "v23": 0.25, "v31": 0.1, "c": 50, "k": 5000},  # fmt: skip
        '<mat_axis type="vector"><a>1,2,0.5</a><d>-1,0.3,2</d></mat_axis>',
    ),
    "fung_ortho_compressible": (
        "Fung-ortho-compressible",
        {"density": 1, "E1": 600, "E2": 300, "E3": 150, "G12": 100, "G23": 60, "G31": 80,
         "v12": 0.3, "v23": 0.25, "v31": 0.1, "c": 50, "k": 2000},  # fmt: skip
        '<mat_axis type="vector"><a>1,2,0.5</a><d>-1,0.3,2</d></mat_axis>',
    ),
    # The isotropic laws for leaflet and patch ground substance (kPa; not
    # fits to data). c2 of Mooney-Rivlin is not zero, so the I2 terms count.
    "mooney_rivlin": ("Mooney-Rivlin", {"density": 1, "k": 5000, "c1": 120, "c2": 35}, ""),
    "coupled_mooney_rivlin": ("coupled Mooney-Rivlin", {"density": 1, "c1": 120, "c2": 35, "k": 5000}, ""),
    "veronda_westmann": ("Veronda-Westmann", {"density": 1, "k": 5000, "c1": 40, "c2": 1.7}, ""),
    "coupled_veronda_westmann": (
        "coupled Veronda-Westmann",
        {"density": 1, "c1": 40, "c2": 1.7, "k": 5000},
        "",
    ),
    "arruda_boyce": ("Arruda-Boyce", {"density": 1, "k": 5000, "mu": 90, "N": 3.5}, ""),
    # Yeoh with three of its six terms; the others take FEBio's default, zero.
    "yeoh": ("Yeoh", {"density": 1, "k": 5000, "c1": 60, "c2": -9, "c3": 14}, ""),
    # One fiber family on its own: the exponential-power law with a shear
    # modulus mu and a fiber that switches on above the stretch lam0, the
    # fiber given by angles. (FEBio reads no mat_axis on a fiber material.)
    "fiber_exp_pow": (
        "fiber-exp-pow",
        {"density": 1, "alpha": 3, "beta": 2.5, "ksi": 50, "mu": 8, "lam0": 1.02},
        '<fiber type="angles"><theta>20</theta><phi>75</phi></fiber>',
    ),
    # A leaflet-like mixture: a coupled Mooney-Rivlin ground substance and
    # that fiber, in material axes of the mixture away from the global frame.
    "mix_fiber_exp_pow": (
        "solid mixture",
        {"density": 1},
        '<solid type="coupled Mooney-Rivlin"><c1>120</c1><c2>35</c2><k>5000</k></solid>'
        '<solid type="fiber-exp-pow"><alpha>3</alpha><beta>2.5</beta><ksi>50</ksi><mu>8</mu><lam0>1.02</lam0>'
        '<fiber type="angles"><theta>20</theta><phi>75</phi></fiber></solid>'
        '<mat_axis type="vector"><a>1,0.2,0.1</a><d>-0.2,1,0.3</d></mat_axis>',
    ),
    # A neo-Hookean ground substance and a fiber with a toe region and a
    # linear continuation; the uniaxial path takes it through both.
    "mix_fiber_pow_linear": (
        "solid mixture",
        {"density": 1},
        '<solid type="neo-Hookean"><E>300</E><v>0.3</v></solid>'
        '<solid type="fiber-pow-linear"><E>3000</E><lam0>1.08</lam0><beta>2.5</beta>'
        '<fiber type="vector"><vector>1,0.3,0.1</vector></fiber></solid>',
    ),
    # The uncoupled mixture: Mooney-Rivlin and the two uncoupled fibers,
    # along different directions, in material axes of the mixture. The bulk
    # modulus is the mixture's.
    "mix_uncoupled_fibers": (
        "uncoupled solid mixture",
        {"density": 1, "k": 5000},
        '<solid type="Mooney-Rivlin"><c1>120</c1><c2>35</c2><k>0</k></solid>'
        '<solid type="fiber-exp-pow-uncoupled"><alpha>3</alpha><beta>2.5</beta><ksi>50</ksi><mu>8</mu><k>0</k>'
        '<fiber type="angles"><theta>20</theta><phi>75</phi></fiber></solid>'
        '<solid type="fiber-pow-linear-uncoupled"><E>3000</E><lam0>1.08</lam0><beta>2.5</beta>'
        '<fiber type="vector"><vector>1,0.3,0.1</vector></fiber></solid>'
        '<mat_axis type="vector"><a>1,0.2,0.1</a><d>-0.2,1,0.3</d></mat_axis>',
    ),
    # Transversely isotropic Mooney-Rivlin with the fiber constants of the
    # FEBio suite's prestrain problems (ps01 to ps04) and c2 not zero. The
    # uniaxial path takes the fiber through its toe (to lam_max 1.055) and
    # onto the linear part.
    "coupled_trans_iso_mooney_rivlin": (
        "coupled trans-iso Mooney-Rivlin",
        {"density": 1, "c1": 4.36, "c2": 1.2, "c3": 2.4, "c4": 30.6, "c5": 323, "lam_max": 1.055, "k": 100},
        '<fiber type="vector"><vector>1,0.3,0.1</vector></fiber>',
    ),
    "trans_iso_mooney_rivlin": (
        "trans iso Mooney-Rivlin",
        {"density": 1, "k": 100, "c1": 4.36, "c2": 1.2, "c3": 2.4, "c4": 30.6, "c5": 323, "lam_max": 1.055},
        '<fiber type="vector"><vector>1,0.3,0.1</vector></fiber>',
    ),
    # The same with c3 = 0, which FEBio's uncoupled fiber replaces by the
    # value that makes the slope continuous at lam_max.
    "trans_iso_mooney_rivlin_c3": (
        "trans iso Mooney-Rivlin",
        {"density": 1, "k": 100, "c1": 4.36, "c2": 1.2, "c3": 0, "c4": 30.6, "c5": 323, "lam_max": 1.055},
        '<fiber type="angles"><theta>20</theta><phi>75</phi></fiber>',
    ),
}


def _rot(axis, deg):
    """Rotation matrix about a unit axis (Rodrigues)."""
    x, y, z = axis
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    C = 1 - c
    return [
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ]


def _matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)
    ]


# Target deformation gradients at the end of the ramp. The applied gradient at
# ramp value s is I + s (F - I), so each file gives ten states along a line.
PATHS = {
    "uniaxial": [[1.30, 0, 0], [0, 0.92, 0], [0, 0, 0.92]],
    "biaxial": [[1.20, 0, 0], [0, 1.20, 0], [0, 0, 0.75]],
    "shear": [[1, 0.40, 0], [0, 1, 0], [0, 0, 1]],
    # A stretch with all components, then a rigid rotation: tests objectivity
    # and every tangent component at once.
    "general": _matmul(
        _rot((1, 2, 3), 25.0),
        [[1.15, 0.10, 0.05], [0.10, 0.95, -0.08], [0.05, -0.08, 1.05]],
    ),
}

# Material point cases. Kept to the models the applications need and the suite
# covers thinly or not at all, plus one neo-Hookean case as a control, since
# that model is in 220 in-scope suite problems.
MATERIAL_POINT_CASES = [
    ("lee_sacks", "uniaxial"),  # no suite problem uses this model
    ("lee_sacks", "biaxial"),  # the leaflet loading state
    ("lee_sacks", "shear"),
    ("lee_sacks", "general"),
    ("hgo_uncoupled", "biaxial"),  # one suite problem (ma34)
    ("hgo_uncoupled", "general"),
    ("hgo_unconstrained", "biaxial"),  # no in-scope suite problem
    ("hgo_unconstrained", "general"),
    ("neo_hookean", "general"),  # control
    ("hgo_uncoupled_rotated", "general"),  # axes away from the global frame
    ("hgo_unconstrained_rotated", "general"),
    ("isotropic_elastic", "general"),  # device frame, no earlier case
    # Ogden: the biaxial path has two equal principal stretches all along,
    # which is the branch of FEBio's tangent for equal eigenvalues.
    ("ogden_uncoupled", "uniaxial"),
    ("ogden_uncoupled", "biaxial"),
    ("ogden_uncoupled", "general"),
    ("ogden_unconstrained", "uniaxial"),
    ("ogden_unconstrained", "biaxial"),
    ("ogden_unconstrained", "general"),
    ("fung_orthotropic", "biaxial"),
    ("fung_orthotropic", "general"),
    ("fung_ortho_compressible", "biaxial"),
    ("fung_ortho_compressible", "general"),
    # Isotropic laws, coupled and uncoupled.
    ("mooney_rivlin", "uniaxial"),
    ("mooney_rivlin", "general"),
    ("coupled_mooney_rivlin", "biaxial"),
    ("coupled_mooney_rivlin", "general"),
    ("veronda_westmann", "general"),
    ("coupled_veronda_westmann", "general"),
    ("arruda_boyce", "general"),
    ("yeoh", "uniaxial"),
    ("yeoh", "general"),
    # Fibers: on their own, and in the two kinds of mixture. The uniaxial
    # path stretches the fibers through their switch (and the toe region of
    # the power-linear one); on the general path some are slack.
    ("fiber_exp_pow", "uniaxial"),
    ("mix_fiber_exp_pow", "uniaxial"),
    ("mix_fiber_exp_pow", "general"),
    ("mix_fiber_pow_linear", "uniaxial"),
    ("mix_fiber_pow_linear", "general"),
    ("mix_uncoupled_fibers", "uniaxial"),
    ("mix_uncoupled_fibers", "general"),
    ("coupled_trans_iso_mooney_rivlin", "uniaxial"),
    ("coupled_trans_iso_mooney_rivlin", "general"),
    ("trans_iso_mooney_rivlin", "uniaxial"),
    ("trans_iso_mooney_rivlin", "general"),
    ("trans_iso_mooney_rivlin_c3", "uniaxial"),
]

# The fiber term of the ma34 parameters (k2 = 524.6) stiffens very quickly, so
# the HGO cases use a quarter of each path: about 5 percent strain.
AMPLITUDE = {
    "hgo_uncoupled": 0.25,
    "hgo_unconstrained": 0.25,
    "hgo_uncoupled_rotated": 0.25,
    "hgo_unconstrained_rotated": 0.25,
}


def target(mat_key, path_key):
    """Deformation gradient at the end of the ramp for one material point case."""
    a = AMPLITUDE.get(mat_key, 1.0)
    F = PATHS[path_key]
    return [[(i == j) + a * (F[i][j] - (i == j)) for j in range(3)] for i in range(3)]


F_VARS = "Fxx;Fxy;Fxz;Fyx;Fyy;Fyz;Fzx;Fzy;Fzz"
S_VARS = "sx;sy;sz;sxy;syz;sxz"
# FEBio's 21 tangent log variables (FEBioMech/FEBioMechModule.cpp). Read the
# values by position, not by name: FELogElemElasticity returns entry n of a
# tens4dmm, which stores the full 6x6 column by column (FECore/tens4dmm.hpp),
# so value n is entry (n % 6, n // 6) in the order xx, yy, zz, xy, yz, xz.
# The 21 values are therefore columns xx, yy, zz in full and the first three
# rows of column xy. The shear-shear entries are not written.
C_VARS = (
    "cxxxx;cxxyy;cyyyy;cxxzz;cyyzz;czzzz;cxxxy;cyyxy;czzxy;cxyxy;cxxyz;"
    "cyyyz;czzyz;cxyyz;cyzyz;cxxxz;cyyxz;czzxz;cxyxz;cyzxz;cxzxz"
)


# --------------------------------------------------------------------------
# Mesh and XML helpers
# --------------------------------------------------------------------------
class Grid:
    """A structured block of hex8 elements with FEBio node ordering."""

    def __init__(self, n, size, origin=(0.0, 0.0, 0.0), first_node=1, first_elem=1,mapping=None):  # fmt: skip
        """mapping, if given, takes the block coordinates to the real ones."""
        self.n, self.size, self.origin = n, size, origin
        self.first_node, self.first_elem = first_node, first_elem
        nx, ny, nz = n
        self.nodes = {}
        for k, j, i in itertools.product(range(nz + 1), range(ny + 1), range(nx + 1)):
            self.nodes[self.nid(i, j, k)] = (
                origin[0] + size[0] * i / nx,
                origin[1] + size[1] * j / ny,
                origin[2] + size[2] * k / nz,
            )
            if mapping:
                self.nodes[self.nid(i, j, k)] = mapping(*self.nodes[self.nid(i, j, k)])
        self.elems = {}
        e = first_elem
        for k, j, i in itertools.product(range(nz), range(ny), range(nx)):
            self.elems[e] = [
                self.nid(i, j, k), self.nid(i + 1, j, k),
                self.nid(i + 1, j + 1, k), self.nid(i, j + 1, k),
                self.nid(i, j, k + 1), self.nid(i + 1, j, k + 1),
                self.nid(i + 1, j + 1, k + 1), self.nid(i, j + 1, k + 1),
            ]  # fmt: skip
            e += 1

    def nid(self, i, j, k):
        nx, ny, _ = self.n
        return self.first_node + i + (nx + 1) * (j + (ny + 1) * k)

    def face_nodes(self, axis, side):
        """Node ids on the min (side 0) or max (side 1) face along an axis."""
        lim = self.n[axis] if side else 0
        out = []
        for k, j, i in itertools.product(*(range(m + 1) for m in reversed(self.n))):
            if (i, j, k)[axis] == lim:
                out.append(self.nid(i, j, k))
        return out

    def face_quads(self, axis, side):
        """Outward-facing quad4 facets on the min (0) or max (1) face of an axis."""
        u, v = [a for a in range(3) if a != axis]
        lim = self.n[axis] if side else 0
        quads = []
        for jv, iu in itertools.product(range(self.n[v]), range(self.n[u])):

            def node(du, dv):
                ijk = [0, 0, 0]
                ijk[axis], ijk[u], ijk[v] = lim, iu + du, jv + dv
                return self.nid(*ijk)

            q = [node(0, 0), node(1, 0), node(1, 1), node(0, 1)]
            # (u, v, axis) is right-handed for axis 0 and 2, left-handed for 1.
            outward = (side == 1) == (axis != 1)
            quads.append(q if outward else q[::-1])
        return quads

    def nodes_xml(self, name):
        rows = "\n".join(
            f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>'
            for i, (x, y, z) in self.nodes.items()
        )
        return f'\t\t<Nodes name="{name}">\n{rows}\n\t\t</Nodes>'

    def elems_xml(self, name):
        rows = "\n".join(
            f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>'
            for i, c in self.elems.items()
        )
        return f'\t\t<Elements type="hex8" name="{name}">\n{rows}\n\t\t</Elements>'


def nodeset(name, ids):
    return f'\t\t<NodeSet name="{name}">{",".join(map(str, ids))}</NodeSet>'


def surface(name, quads):
    rows = "\n".join(
        f'\t\t\t<quad4 id="{i + 1}">{",".join(map(str, q))}</quad4>'
        for i, q in enumerate(quads)
    )
    return f'\t\t<Surface name="{name}">\n{rows}\n\t\t</Surface>'


def material_xml(mid, name, key, overrides=None):
    ftype, params, extra = MATERIALS[key]
    params = {**params, **(overrides or {})}
    body = "".join(f"\n\t\t\t<{k}>{v}</{k}>" for k, v in params.items())
    if extra:
        body += f"\n\t\t\t{extra}"
    return (
        f'\t\t<material id="{mid}" name="{name}" type="{ftype}">{body}\n\t\t</material>'
    )


def load_curve(cid, points, interpolate="LINEAR"):
    pts = "".join(f"\n\t\t\t\t<pt>{t:g},{v:g}</pt>" for t, v in points)
    return (
        f'\t\t<load_controller id="{cid}" type="loadcurve">\n'
        f"\t\t\t<interpolate>{interpolate}</interpolate>\n"
        f"\t\t\t<extend>CONSTANT</extend>\n"
        f"\t\t\t<points>{pts}\n\t\t\t</points>\n"
        f"\t\t</load_controller>"
    )


def control(analysis="STATIC", steps=10, dt=0.1, extra=""):
    return (
        "\t<Control>\n"
        f"\t\t<analysis>{analysis}</analysis>\n"
        f"\t\t<time_steps>{steps}</time_steps>\n"
        f"\t\t<step_size>{dt:g}</step_size>\n"
        '\t\t<solver type="solid">\n'
        "\t\t\t<symmetric_stiffness>symmetric</symmetric_stiffness>\n"
        "\t\t\t<max_refs>25</max_refs>\n"
        "\t\t\t<dtol>1e-7</dtol>\n"
        "\t\t\t<etol>1e-12</etol>\n"
        "\t\t\t<rtol>0</rtol>\n"
        "\t\t\t<lstol>0.9</lstol>\n"
        f"{extra}"
        '\t\t\t<qn_method type="BFGS">\n'
        "\t\t\t\t<max_ups>0</max_ups>\n"
        "\t\t\t</qn_method>\n"
        "\t\t</solver>\n"
        "\t</Control>"
    )


def docstring(*functions):
    """The docstrings of the functions, without their indentation, for a comment.

    Python 3.13 removes a docstring's indentation when it compiles it, and
    earlier versions keep it, so a comment made from ``__doc__`` as it is
    differs between versions, and with it the hash a reference records.
    """
    return "\n\n".join(inspect.cleandoc(f.__doc__) for f in functions)


def deck(comment, sections):
    body = "\n".join(s for s in sections if s)
    return (
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n'
        f"<!--\n{comment.strip()}\n\nGenerated by references/small_problems/generate.py "
        "(FEBio-Warp verification harness). Synthetic.\n-->\n"
        '<febio_spec version="4.0">\n\t<Module type="solid"/>\n'
        f"{body}\n</febio_spec>\n"
    )


def section(tag, *rows):
    return f"\t<{tag}>\n" + "\n".join(rows) + f"\n\t</{tag}>"


def output(*records):
    plot = (
        '\t\t<plotfile type="febio">\n'
        '\t\t\t<var type="displacement"/>\n\t\t\t<var type="stress"/>\n'
        '\t\t\t<var type="reaction forces"/>\n\t\t</plotfile>'
    )
    log = (
        "\t\t<logfile>\n"
        + "\n".join(f"\t\t\t{r}" for r in records)
        + "\n\t\t</logfile>"
    )
    return section("Output", plot, log)


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
def material_point(mat_key, path_key):
    grid = Grid((1, 1, 1), (1, 1, 1))
    F = target(mat_key, path_key)
    fstr = ",".join(f"{F[i][j]:.17g}" for i in range(3) for j in range(3))
    ftype = MATERIALS[mat_key][0]
    comment = (
        f"Material point check: {ftype}, {path_key} deformation.\n"
        "One hex8 element, every node driven by x = F X scaled by a linear ramp,\n"
        "so the deformation is uniform and the logged element values are point\n"
        "values. Log record 1: deformation gradient. 2: Cauchy stress.\n"
        "3: spatial tangent, first 21 entries of the 6x6 stored by column."
    )
    return deck(
        comment,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", mat_key)),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                nodeset("all", list(grid.nodes)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                '\t\t<bc name="F" node_set="all" type="prescribed deformation">\n'
                '\t\t\t<scale lc="1">1</scale>\n'
                f"\t\t\t<F>{fstr}</F>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                f'<element_data data="{F_VARS}" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
                f'<element_data data="{C_VARS}" delim=","/>',
            ),
        ],
    )


def chord():
    """One nonlinear spring between a fixed block and a translated block.

    Force curve and scale are those of chord A1 in the mitral model: slack up
    to 4 mm of elongation, then 60 N/mm. The upper block is translated rigidly
    (so it carries no stress) by 0 -> 6 -> 0 mm; the spring force is the only
    load on it and is read as "discrete element force" and as the reaction.
    Expected: force = 60 * max(0, elongation - 4).
    """
    lower = Grid((1, 1, 1), (1, 1, 1))
    upper = Grid((1, 1, 1), (1, 1, 1), origin=(0, 0, 11), first_node=9, first_elem=2)
    a, b = lower.nid(0, 0, 1), upper.nid(0, 0, 0)  # 10 mm apart along z
    return deck(
        docstring(chord),
        [
            control(steps=24, dt=0.5),
            section("Material", material_xml(1, "block", "neo_hookean")),
            section(
                "Mesh",
                lower.nodes_xml("Lower"),
                upper.nodes_xml("Upper"),
                lower.elems_xml("PartLower"),
                upper.elems_xml("PartUpper"),
                nodeset("lower", list(lower.nodes)),
                nodeset("upper", list(upper.nodes)),
                f'\t\t<DiscreteSet name="chord">\n\t\t\t<delem>{a},{b}</delem>\n\t\t</DiscreteSet>',
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="PartLower" mat="block"/>',
                '\t\t<SolidDomain name="PartUpper" mat="block"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="lower" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="fixxy" node_set="upper" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                '\t\t<bc name="pull" node_set="upper" type="prescribed displacement">\n'
                '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">1</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Discrete",
                '\t\t<discrete_material id="1" name="chord" type="nonlinear spring">\n'
                "\t\t\t<scale>60</scale>\n\t\t\t<measure>elongation</measure>\n"
                '\t\t\t<force type="point">\n'
                "\t\t\t\t<interpolate>linear</interpolate>\n"
                "\t\t\t\t<extend>extrapolate</extend>\n"
                "\t\t\t\t<points>\n\t\t\t\t\t<pt>0,0</pt>\n\t\t\t\t\t<pt>4,0</pt>\n"
                "\t\t\t\t\t<pt>5,1</pt>\n\t\t\t\t</points>\n\t\t\t</force>\n"
                "\t\t</discrete_material>",
                '\t\t<discrete dmat="1" discrete_set="chord"/>',
            ),
            section("LoadData", load_curve(1, [(0, 0), (6, 6), (12, 0)])),
            output(
                f'<node_data data="uz;Rz" delim=",">{b}</node_data>',
                '<element_data data="discrete element elongation;discrete element force" '
                'delim="," elem_set="chord"/>',
            ),
        ],
    )


# One fixed point below a block, off its axis, so the four chords differ in
# length and in tension. Lengths in mm, forces in N.
_CHORD_APEX = (0.4, 0.7, 0.0)


def _chord_network(doc, chord_sections, log_records, material_rows, drive="load"):
    """A 2 x 2 x 1 mm block 10 mm above a fixed point, held by four chords
    from that point to its lower corners. Its upper face is pulled away from
    the point, by nodal loads (drive "load") or by a prescribed displacement
    (drive "displacement"), and is held in x and y."""
    block = Grid((1, 1, 1), (2, 2, 1), origin=(0, 0, 10))
    apex = 9
    lower, upper = block.face_nodes(2, 0), block.face_nodes(2, 1)
    apex_xml = (
        '\t\t<Nodes name="Apex">\n'
        f'\t\t\t<node id="{apex}">{_CHORD_APEX[0]:.17g},{_CHORD_APEX[1]:.17g},{_CHORD_APEX[2]:.17g}</node>\n'
        "\t\t</Nodes>"
    )
    mesh, domains, extra = chord_sections(apex, lower)
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", *material_rows),
            section(
                "Mesh",
                block.nodes_xml("Block"),
                apex_xml,
                block.elems_xml("Block"),
                *mesh,
                nodeset("apex", [apex]),
                nodeset("upper", upper),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Block" mat="block"/>', *domains),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="apex" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="upper" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                *(
                    [
                        '\t\t<bc name="pull" node_set="upper" type="prescribed displacement">\n'
                        '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">0.3</value>\n'
                        "\t\t\t<relative>0</relative>\n\t\t</bc>"
                    ]
                    if drive == "displacement"
                    else []
                ),
            ),
            *(
                [
                    section(
                        "Loads",
                        '\t\t<nodal_load name="pull" node_set="upper" type="nodal_load">\n'
                        "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
                        '\t\t\t<scale lc="1">2.5</scale>\n\t\t</nodal_load>',
                    )
                ]
                if drive == "load"
                else []
            ),
            *extra,
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                f'<node_data data="ux;uy;uz" delim=",">{",".join(map(str, lower + upper))}</node_data>',
                # FEBio's R is zero at fixed components, so the reaction is
                # logged on the upper face and not at the fixed point.
                f'<node_data data="Rx;Ry;Rz" delim=",">{",".join(map(str, upper))}</node_data>',
                *log_records,
            ),
        ],
    )


def truss_chords():
    """A block held by four truss chords from one fixed point.

    Trusses that share nodes with solid elements, in a network where the load
    is shared: the four chords run from a fixed point (a papillary tip) to the
    lower corners of a block, and the block is pulled away from the point by
    10 N in total. The point is off the axis of the block, so the chords have
    four lengths and four tensions. Chord material as in Mangine, Laurence et
    al. (arXiv 2411.09599): linear truss, E = 150 MPa, area 1 mm^2.
    The chord tension is not a FEBio output for trusses. It follows from the
    logged Cauchy stress as N = s A L / l, with s the stress along the chord
    (v = 0.5, so J = 1), and the four tensions balance the applied load.
    """

    def sections(apex, lower):
        rows = "\n".join(f'\t\t\t<elem id="{2 + k}">{apex},{n}</elem>' for k, n in enumerate(lower))
        mesh = [f'\t\t<Elements type="line2" name="Chords">\n{rows}\n\t\t</Elements>']
        domains = [
            '\t\t<BeamDomain name="Chords" mat="chord" type="linear-truss">\n'
            "\t\t\t<cross_sectional_area>1</cross_sectional_area>\n\t\t</BeamDomain>"
        ]
        return mesh, domains, []

    feb = _chord_network(
        docstring(truss_chords),
        sections,
        ['<element_data data="sx;sy;sz;sxy;syz;sxz" delim="," elem_set="Chords"/>'],
        [
            material_xml(1, "block", "neo_hookean", {"E": 100}),
            material_xml(2, "chord", "chord_truss"),
        ],
    )
    # The plot file also holds the stretch of the trusses.
    last = '<var type="reaction forces"/>\n'
    return feb.replace(last, last + '\t\t\t<var type="truss stretch"/>\n')


def spring_chords():
    """A block held by four spring chords from one fixed point.

    The geometry of ch_truss_chords, with the chords as springs of FEBio's
    three spring types, one discrete set each:

        linear        one chord, "linear spring", E = 15 N/mm
        tension_only  two chords, "tension-only linear spring", E = 15 N/mm,
                      slack_length = 0.05 mm
        curve         one chord, "nonlinear spring" with the three-point
                      curve of the valve models, written so that it is the
                      same law as tension_only (slack 0.05 mm, then 15 N/mm)

    15 N/mm is the stiffness E A / L of a 10 mm chord of the truss case. The
    upper face of the block is moved 0.3 mm away from the point by a
    prescribed displacement, and not by a load as in the truss case: with
    three of the four chords slack at the start, a load-driven block would
    have no stiffness against tilting in the first iteration. The chords pass
    from slack into tension during the run.
    """

    def sections(apex, lower):
        def dset(name, nodes):
            rows = "\n".join(f"\t\t\t<delem>{apex},{n}</delem>" for n in nodes)
            return f'\t\t<DiscreteSet name="{name}">\n{rows}\n\t\t</DiscreteSet>'

        mesh = [dset("linear", lower[:1]), dset("tension_only", lower[1:3]), dset("curve", lower[3:])]
        discrete = section(
            "Discrete",
            '\t\t<discrete_material id="1" name="linear" type="linear spring">\n\t\t\t<E>15</E>\n'
            "\t\t</discrete_material>",
            '\t\t<discrete_material id="2" name="tension_only" type="tension-only linear spring">\n'
            "\t\t\t<E>15</E>\n\t\t\t<slack_length>0.05</slack_length>\n\t\t</discrete_material>",
            '\t\t<discrete_material id="3" name="curve" type="nonlinear spring">\n'
            "\t\t\t<scale>15</scale>\n\t\t\t<measure>elongation</measure>\n"
            '\t\t\t<force type="point">\n'
            "\t\t\t\t<interpolate>linear</interpolate>\n"
            "\t\t\t\t<extend>extrapolate</extend>\n"
            "\t\t\t\t<points>\n\t\t\t\t\t<pt>0,0</pt>\n\t\t\t\t\t<pt>0.05,0</pt>\n"
            "\t\t\t\t\t<pt>1.05,1</pt>\n\t\t\t\t</points>\n\t\t\t</force>\n"
            "\t\t</discrete_material>",
            '\t\t<discrete dmat="1" discrete_set="linear"/>',
            '\t\t<discrete dmat="2" discrete_set="tension_only"/>',
            '\t\t<discrete dmat="3" discrete_set="curve"/>',
        )
        return mesh, [], [discrete]

    return _chord_network(
        docstring(spring_chords),
        sections,
        [
            f'<element_data data="discrete element elongation;discrete element force" delim="," elem_set="{name}"/>'
            for name in ("linear", "tension_only", "curve")
        ],
        [material_xml(1, "block", "neo_hookean", {"E": 100})],
        drive="displacement",
    )


def _block_bcs(grid):
    """Symmetry planes on x=0, y=0, z=0 so a block deforms uniformly."""
    rows = []
    for axis, name in enumerate("xyz"):
        flags = "".join(f"<{d}_dof>{int(d == name)}</{d}_dof>" for d in "xyz")
        rows.append(nodeset(f"{name}0", grid.face_nodes(axis, 0)))
        rows.append(
            f'\t\t<bc name="sym{name}" node_set="{name}0" type="zero displacement">\n'
            f"\t\t\t{flags}\n\t\t</bc>"
        )
    return rows[0::2], rows[1::2]


def hgo_three_field_block():
    """Uncoupled HGO block in a three-field domain, pulled along the fiber mean.

    A 2x2x2 hex8 block with the material of suite problem ma34, far smaller
    than ma34 itself. Symmetry planes on three faces, x displacement
    prescribed on the fourth to 20 percent stretch. The response is uniform.
    """
    grid = Grid((2, 2, 2), (1, 1, 1))
    sets, bcs = _block_bcs(grid)
    return deck(
        docstring(hgo_three_field_block),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "hgo_uncoupled")),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *sets,
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Part1" mat="m" type="three-field-solid">\n'
                "\t\t\t<laugon>1</laugon>\n\t\t\t<atol>0.01</atol>\n"
                "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
                "\t\t</SolidDomain>",
            ),
            section(
                "Boundary",
                *bcs,
                '\t\t<bc name="pull" node_set="x1" type="prescribed displacement">\n'
                '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">0.2</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                f'<element_data data="{F_VARS}" delim=","/>',
                f'<element_data data="{S_VARS};J" delim=","/>',
                '<node_data data="ux;uy;uz;Rx" delim=","/>',
            ),
        ],
    )


def hgo_element_axes_block():
    """Material axes per element, from <ElementData type="mat_axis">.

    A 2 x 2 x 2 hex8 block of HGO unconstrained. The face x = 0 is held, the
    face x = 1 is pulled 5 percent in x and held in y and z, and the other
    nodes are free. Each of the eight elements has its own vectors a and d:
    a turns about z by 20 degrees from one element to the next and tips out
    of the plane, d is neither a unit vector nor perpendicular to a, so the
    construction of the frame (e1 = a, e3 = a x d, e2 = e3 x e1, normalized)
    is part of the comparison. The material also has a <mat_axis> of its
    own, along the global axes: FEBio sets the element map as the material's
    mat_axis, which replaces it (FEBioMeshDataSection4::ParseMaterialAxes).
    With the free nodes, the displacements depend on the frames.
    """
    grid = Grid((2, 2, 2), (1, 1, 1))
    rows = []
    for lid in range(1, len(grid.elems) + 1):
        angle = math.radians(20.0 * (lid - 1))
        a = (1.5 * math.cos(angle), 1.5 * math.sin(angle), 0.1 * (lid - 4))
        d = (-0.7 * math.sin(angle) + 0.2, 0.7 * math.cos(angle), 0.3)
        rows.append(
            f'\t\t\t<e lid="{lid}">\n'
            f"\t\t\t\t<a>{a[0]:.12g},{a[1]:.12g},{a[2]:.12g}</a>\n"
            f"\t\t\t\t<d>{d[0]:.12g},{d[1]:.12g},{d[2]:.12g}</d>\n"
            "\t\t\t</e>"
        )
    return deck(
        inspect.cleandoc(hgo_element_axes_block.__doc__),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "hgo_unconstrained")),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                nodeset("x0", grid.face_nodes(0, 0)),
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "MeshData",
                '\t\t<ElementData type="mat_axis" elem_set="Part1">\n' + "\n".join(rows) + "\n\t\t</ElementData>",
            ),
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="x0" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="x1" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="pull" node_set="x1" type="prescribed displacement">\n'
                '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">0.05</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                f'<element_data data="{S_VARS}" delim=","/>',
                '<node_data data="ux;uy;uz;Rx;Ry;Rz" delim=","/>',
            ),
        ],
    )


def damped_block(doc=None, damping="<C>2</C>", curves=(), steps=200):
    """Mass damping on a solid element.

    One neo-Hookean hex8 (E = 1, density = 1) with symmetry planes, a pressure
    of -0.05 (tension) stepped onto the top face at t = 0, dynamic analysis,
    mass damping C = 2. The top displacement overshoots and decays to the
    static value. The suite exercises mass damping only on truss elements
    (dy17); this is the same load on a solid.
    """
    grid = Grid((1, 1, 1), (1, 1, 1))
    sets, bcs = _block_bcs(grid)
    return deck(
        doc or docstring(damped_block),
        [
            control("DYNAMIC", steps=steps, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *sets,
                surface("top", grid.face_quads(2, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section("Boundary", *bcs),
            section(
                "Loads",
                '\t\t<surface_load name="pull" surface="top" type="pressure">\n'
                '\t\t\t<pressure lc="1">-0.05</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t</surface_load>",
                '\t\t<body_load elem_set="Part1" type="mass damping">\n'
                f"\t\t\t{damping}\n\t\t</body_load>",
            ),
            section("LoadData", load_curve(1, [(0, 1), (20, 1)]), *curves),
            output(
                f'<node_data data="uz;vz" delim=",">{grid.nid(1, 1, 1)}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def damped_block_ramped():
    """Mass damping with C on a load curve.

    The block of bk_mass_damping, over 100 steps, with the damping
    coefficient on a load curve: C = 2 times a factor that rises from 0 at
    t = 0 to 1 at t = 4 and falls to 0.25 at t = 10. The block rings freely
    at first, is damped most at t = 4, and less again afterwards. FEBio
    takes the current value of C in the damping force and in its stiffness.
    """
    return damped_block(
        inspect.cleandoc(damped_block_ramped.__doc__),
        damping='<C lc="2">2</C>',
        curves=[load_curve(2, [(0, 0), (4, 1), (10, 0.25)])],
        steps=100,
    )


def body_force_block():
    """A constant body force on a solid, static, with a prescribed face.

    Two neo-Hookean hex8 (E = 1, v = 0.3, density = 2) stacked in z, with
    symmetry planes. The top face is moved in z by a prescribed displacement
    that ramps to 0.05, and a body force of type "const" ramps to (0.03, 0,
    0.08) per unit mass, its x and z components on load curves of their own.
    FEBio applies a body force f as -density f, so the column is pushed
    towards -x and -z. The log has the displacement and the reaction force of
    every node: at the prescribed components the reaction counts the body
    force, at the fixed ones FEBio reports zero.
    """
    grid = Grid((1, 1, 2), (1, 1, 2))
    sets, bcs = _block_bcs(grid)
    return deck(
        inspect.cleandoc(body_force_block.__doc__),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 2})),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *sets,
                nodeset("top", grid.face_nodes(2, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                *bcs,
                '\t\t<bc name="move" node_set="top" type="prescribed displacement">\n'
                '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">0.05</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<body_load name="weight" type="const">\n'
                '\t\t\t<x lc="2">0.03</x>\n\t\t\t<y>0</y>\n\t\t\t<z lc="1">0.08</z>\n'
                "\t\t</body_load>",
            ),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (1, 1)]),
                load_curve(2, [(0, 0), (0.5, 1), (1, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<node_data data="Rx;Ry;Rz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def penta6_block(dynamic=False):
    """A block of penta6 solids under loads: {how}.

    A unit block of 2 x 2 x 2 hex cells, each cut along a diagonal of
    its bottom face into two six-node wedges, so 16 penta6 on 27 nodes, with
    the middle node moved off the center so that no element is a right
    prism. Neo-Hookean (E = 1, v = 0.3, density = 2), bottom face fixed.
    A nodal force of 0.004 in z on each of the nine top nodes and a body
    force of type "const" of 0.05 per unit mass in x.

    {loading}

    penta6 has FEBio's six integration points (FEPenta6G6), and with a
    coupled material runs as "elastic-solid". Every node above the bottom
    face is free, so the displacements depend on the size of the internal
    force and, through the body force, on the mass of the elements: a case
    whose loaded components are all prescribed would show neither. The
    penta6 problems of the suite are multiphasic, fluid or rigid, or mix
    element types and a rigid wall (sh25).
    """
    grid = Grid((2, 2, 2), (1.0, 1.0, 1.0))
    middle = grid.nid(1, 1, 1)
    grid.nodes[middle] = (0.56, 0.47, 0.54)
    wedges = []
    for c in grid.elems.values():
        wedges.append([c[0], c[1], c[2], c[4], c[5], c[6]])
        wedges.append([c[0], c[2], c[3], c[4], c[6], c[7]])
    elem_rows = "\n".join(
        f'\t\t\t<elem id="{k + 1}">{",".join(map(str, w))}</elem>' for k, w in enumerate(wedges)
    )
    loads = [
        '\t\t<nodal_load name="lift" node_set="top" type="nodal_load">\n'
        "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
        '\t\t\t<scale lc="1">0.004</scale>\n\t\t</nodal_load>',
        '\t\t<body_load name="push" type="const">\n'
        '\t\t\t<x lc="1">0.05</x>\n\t\t\t<y>0</y>\n\t\t\t<z>0</z>\n'
        "\t\t</body_load>",
    ]
    if dynamic:
        how = "a dynamic step with mass damping"
        loading = (
            "Both loads are stepped on at t = 0 and mass damping has C = 1: dynamic analysis, 100 steps\n"
            "    of 0.1. The block rings and settles; the inertia and the damping act through the\n"
            "    consistent mass of the wedges."
        )
        loads.append(
            '\t\t<body_load elem_set="Part1" type="mass damping">\n\t\t\t<C>1</C>\n\t\t</body_load>'
        )
        ctrl, curve = control("DYNAMIC", steps=100, dt=0.1), load_curve(1, [(0, 1), (10, 1)])
    else:
        how = "static"
        loading = "Both loads ramp up over ten static steps."
        ctrl, curve = control(steps=10, dt=0.1), load_curve(1, [(0, 0), (1, 1)])
    doc = inspect.cleandoc(penta6_block.__doc__).format(how=how, loading=loading)
    records = ['<node_data data="ux;uy;uz" delim=","/>']
    if dynamic:
        records.append('<node_data data="vx;vy;vz" delim=","/>')
    records.append(f'<element_data data="{S_VARS}" delim=","/>')
    return deck(
        doc,
        [
            ctrl,
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 2})),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                f'\t\t<Elements type="penta6" name="Part1">\n{elem_rows}\n\t\t</Elements>',
                nodeset("base", grid.face_nodes(2, 0)),
                nodeset("top", grid.face_nodes(2, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="base" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section("Loads", *loads),
            section("LoadData", curve),
            output(*records),
        ],
    )


def tri3_shell_patch(dynamic=False):
    """A patch of tri3 shells under loads: {how}.

    A curved sheet (z = 0.2 x^2 + 0.1 x y over the unit square) of 3 x 3
    cells, each cut into two triangles: 18 tri3 `elastic-shell` elements on
    16 nodes, neo-Hookean (E = 1, v = 0.3, density = 2), thickness 0.1 from
    the domain. The edge x = 0 is clamped: displacement and shell
    displacement fixed. A nodal force of 2e-4 in z on each node of the edge
    x = 1 and a body force of type "const" of 0.02 per unit mass in y.

    {loading}

    The sheet is curved, so the nodal directors are averages over elements
    that meet at an angle, and every node off the clamped edge is free on
    both faces: the displacements depend on the size of the internal force
    and, through the body force, on the mass of the elements. FEBio's tri3
    shell has six integration points (FEShellTri3G6), the points of penta6,
    and with a coupled material runs as "elastic-shell". Suite sh65 is the
    larger tri3 problem (11,985 nodes); the loads here are a nodal force and
    a body force and not a pressure, which is read on quad4 facets only.
    """
    n = 3
    sheet = Sheet((n, n), lambda u, v: (u, v, 0.2 * u * u + 0.1 * u * v))
    triangles = []
    for c in sheet.elems.values():
        triangles.append([c[0], c[1], c[2]])
        triangles.append([c[0], c[2], c[3]])
    node_rows = "\n".join(
        f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in sheet.nodes.items()
    )
    elem_rows = "\n".join(
        f'\t\t\t<elem id="{k + 1}">{",".join(map(str, t))}</elem>' for k, t in enumerate(triangles)
    )
    loads = [
        '\t\t<nodal_load name="lift" node_set="free_edge" type="nodal_load">\n'
        "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
        '\t\t\t<scale lc="1">2e-4</scale>\n\t\t</nodal_load>',
        '\t\t<body_load name="push" type="const">\n'
        '\t\t\t<x>0</x>\n\t\t\t<y lc="1">0.02</y>\n\t\t\t<z>0</z>\n'
        "\t\t</body_load>",
    ]
    if dynamic:
        how = "a dynamic step with mass damping"
        loading = (
            "Both loads are stepped on at t = 0 and mass damping has C = 2: dynamic analysis, 100 steps\n"
            "of 0.05. The patch swings and settles; the inertia and the damping act through the\n"
            "consistent mass of the shell elements."
        )
        loads.append(
            '\t\t<body_load elem_set="Part1" type="mass damping">\n\t\t\t<C>2</C>\n\t\t</body_load>'
        )
        ctrl, curve = control("DYNAMIC", steps=100, dt=0.05), load_curve(1, [(0, 1), (5, 1)])
    else:
        how = "static"
        loading = "Both loads ramp up over ten static steps."
        ctrl, curve = control(steps=10, dt=0.1), load_curve(1, [(0, 0), (1, 1)])
    doc = inspect.cleandoc(tri3_shell_patch.__doc__).format(how=how, loading=loading)
    records = ['<node_data data="ux;uy;uz" delim=","/>']
    if dynamic:
        records.append('<node_data data="vx;vy;vz" delim=","/>')
    records.append(f'<element_data data="{S_VARS}" delim=","/>')
    return deck(
        doc,
        [
            ctrl,
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 2})),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="tri3" name="Part1">\n{elem_rows}\n\t\t</Elements>',
                nodeset("clamped", sheet.edge(lambda i, j: i == 0)),
                nodeset("free_edge", sheet.edge(lambda i, j: i == n)),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Part1" mat="m" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0.1</shell_thickness>\n\t\t</ShellDomain>",
            ),
            section(
                "Boundary",
                '\t\t<bc name="clamp_front" node_set="clamped" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp_back" node_set="clamped" type="zero shell displacement">\n'
                "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
            ),
            section("Loads", *loads),
            section("LoadData", curve),
            output(*records),
        ],
    )


def three_field_penalty_block():
    """The block of bk_hgo_three_field without the augmented Lagrangian.

    The same 2 x 2 x 2 hex8 block of uncoupled Holzapfel-Gasser-Ogden in a
    three-field domain, pulled along the fiber mean to 20 percent stretch,
    with the domain's settings left at FEBio's defaults: `laugon` 0, so the
    pressure of an element is U'(eJ) of its average dilatation and nothing
    else (FE3FieldElasticSolidDomain::UpdateElementStress). This is the form
    an input gets that gives its solid domain no settings. The lateral faces
    are free, so the stretch across the fibers follows from the balance of
    the deviatoric stress and that pressure.
    """
    text = hgo_three_field_block()
    start = text.index("\t\t\t<laugon>1</laugon>")
    end = text.index("\t\t</SolidDomain>")
    assert text.count("<laugon>1</laugon>") == 1
    text = text[:start] + text[end:]
    return text.replace(docstring(hgo_three_field_block).strip(), inspect.cleandoc(three_field_penalty_block.__doc__))


def three_field_wedges():
    """A block of penta6 with an uncoupled material: the three-field wedge.

    The 16 wedges of bk_penta6_block (a unit block of 2 x 2 x 2 hex cells,
    each cut in two, the middle node off the center) with uncoupled
    Holzapfel-Gasser-Ogden (the material of bk_hgo_three_field, k = 100) and
    a solid domain that names no type: FEBio then runs penta6 with an
    uncoupled material as "three-field-solid" (FESolidDomainFactory). Bottom
    face fixed; a nodal force of 1e-5 in z on each of the nine top nodes and
    a body force of type "const" of 0.002 per unit mass in x ramp up over ten
    static steps (the matrix of this material is soft: c = 0.00764).

    The response is not uniform: the dilatation differs from element to
    element, so the pressures do, and the dilatational stiffness, which
    couples the nodes of one element, is exercised on distorted wedges.
    Every node above the base is free.
    """
    text = penta6_block()
    material = material_xml(1, "m", "neo_hookean", {"density": 2})
    assert text.count(material) == 1
    text = text.replace(material, material_xml(1, "m", "hgo_uncoupled"))
    for old, new in (
        ('<scale lc="1">0.004</scale>', '<scale lc="1">1e-05</scale>'),
        ('<x lc="1">0.05</x>', '<x lc="1">0.002</x>'),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    start, end = text.index("<!--\n") + 5, text.index("\n\nGenerated by")
    return text[:start] + inspect.cleandoc(three_field_wedges.__doc__) + text[end:]


def edge_on_plate(r0_min=None):
    """An edge pressed onto a plate under the edge-to-surface contact potential.

    A neo-Hookean plate of 3 x 3 x 1 hex8 (1.5 x 1.5 x 0.5, E = 1,
    v = 0.3), bottom face fixed. Above it a bar of 3 x 1 x 1 hex8 of the
    same material, 1.1 long with a square section of side 0.4, turned by 45
    degrees about its axis so that one of its long edges points down, 0.6
    above the plate; its nodes do not line up with those of the plate. The
    nodes of the bar away from that edge are lowered by 0.45 over ten static
    steps, their other components fixed. The four nodes of the edge itself
    are free: they are held by the bar and pushed back by the plate.

    The constraint is FEBio's `edge-to-surface contact potential`
    (FEEdgeToSurfaceContactPotential) between that edge and the top surface
    of the plate, with the law of the contact potential (kc = 1e-2, p = 4,
    R_in = 0.3, R_out = 0.5). An edge element has its two integration
    points at its nodes, each with half its current length (FE_LINE2NI); a
    facet has FEBio's four Gauss points.

    Logged: the displacement of every node, so the edge nodes show how the
    contact force is shared between them and the plate how it is spread
    over the facets, and the stress of every element. No suite or
    repository input uses this interface. (FEBio's nodal reaction does not
    count contact forces, so a reaction at prescribed edge nodes would be
    zero and show nothing: the edge nodes are left free for that reason.)
    """
    plate = Grid((3, 3, 1), (1.5, 1.5, 0.5))
    root = 1.0 / math.sqrt(2.0)

    def turned(x, y, z):
        # The bar's section turned by 45 degrees about x: its edge y = z = 0
        # is the lowest, at z = 1.1, above the line y = 0.7 of the plate, off its
        # middle in x and in y.
        return (0.15 + x, 0.7 + (y - z) * root, 1.1 + (y + z) * root)

    bar = Grid(
        (3, 1, 1), (1.1, 0.4, 0.4), first_node=max(plate.nodes) + 1, first_elem=len(plate.elems) + 1, mapping=turned
    )
    edge_nodes = [bar.nid(i, 0, 0) for i in range(4)]
    driven = [n for n in bar.nodes if n not in edge_nodes]
    edge_rows = "\n".join(
        f'\t\t\t<line2 id="{k + 1}">{edge_nodes[k]},{edge_nodes[k + 1]}</line2>' for k in range(3)
    )
    doc = inspect.cleandoc(edge_on_plate.__doc__)
    if r0_min is not None:
        doc += (
            f"\n\nThis copy sets R0_min to {r0_min}, a little more than the 0.6 the edge starts above the"
            " plate: the closest point pairs fail the reference-distance test on their own, and their element"
            " pairs are active through other point pairs. FEBio develop since commit a2a2bdac compares the"
            " distance with R0_min (4.13.0 compared its square), per element pair as between surfaces."
        )
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                plate.nodes_xml("Plate"),
                bar.nodes_xml("Bar"),
                plate.elems_xml("PartPlate"),
                bar.elems_xml("PartBar"),
                nodeset("base", plate.face_nodes(2, 0)),
                nodeset("driven", driven),
                f'\t\t<Edge name="wire">\n{edge_rows}\n\t\t</Edge>',
                surface("plate_top", plate.face_quads(2, 1)),
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="PartPlate" mat="m"/>',
                '\t\t<SolidDomain name="PartBar" mat="m"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="base" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="driven" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                '\t\t<bc name="lower" node_set="driven" type="prescribed displacement">\n'
                '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">-0.45</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Constraints",
                '\t\t<constraint name="wire_on_plate" type="edge-to-surface contact potential" surface="plate_top">\n'
                "\t\t\t<kc>1e-2</kc>\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.3</R_in>\n\t\t\t<R_out>0.5</R_out>\n"
                f"\t\t\t<R0_min>{r0_min if r0_min is not None else 0}</R0_min>\n\t\t\t<w_tol>0</w_tol>\n"
                "\t\t\t<edgelist>wire</edgelist>\n\t\t</constraint>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def beam_cantilever_3d():
    """FEBio's beam, `linear-beam`, bent and twisted out of its plane.

    Two cantilevers, each clamped at one end (displacement and rotation
    fixed) and loaded at the other by nodal forces and moments that ramp up
    over ten static steps:

    - "Straight2": four line2 elements along (2, 1, 0.5) / |.|, length 2;
      a force (0, 0.16, -0.24) and a moment (0.16, 0, 0.24) at the tip.
    - "Straight3": two line3 elements along z, length 2; a force
      (0.24, -0.16, 0) and a moment (0.08, 0.16, 0.16) at the tip. The tips
      turn by about a radian.

    The section has different stiffnesses in every direction (E = 10,
    G = 4, A = 1, A1 = 0.8, A2 = 0.7, I1 = 0.05, I2 = 0.08), so bending
    about the two axes, shear, extension and torsion all act, and the
    rotations of the cross sections are about axes that change along the
    beam and from iterate to iterate. The suite problems bt02 and bt03 bend
    in one plane, where rotations add like numbers; here they do not. The
    elements are not along a coordinate axis in the first part, so the rule
    for the element frame matters too.

    The stiffness of the beam is not symmetric, so FEBio needs a linear
    solver that takes a non-symmetric matrix (Pardiso): this reference is
    made with a FEBio build with MKL. The plot file is stored with it, for
    the nodal rotation and the four beam variables.
    """
    def unit(v):
        length = math.sqrt(sum(c * c for c in v))
        return [c / length for c in v]

    a = unit((2.0, 1.0, 0.5))
    first = [(0.5 * k * a[0], 0.5 * k * a[1], 0.5 * k * a[2]) for k in range(5)]
    second = [(1.0, 2.0, 0.5 * k) for k in range(5)]
    nodes = first + second
    node_rows = "\n".join(
        f'\t\t\t<node id="{i + 1}">{x:.15g},{y:.15g},{z:.15g}</node>' for i, (x, y, z) in enumerate(nodes)
    )
    line2 = "\n".join(f'\t\t\t<elem id="{k + 1}">{k + 1},{k + 2}</elem>' for k in range(4))
    # line3: the two ends, then the middle (FEBio's order).
    line3 = "\n".join(
        f'\t\t\t<elem id="{5 + k}">{6 + 2 * k},{8 + 2 * k},{7 + 2 * k}</elem>' for k in range(2)
    )
    material = (
        '\t\t<material id="1" name="wire" type="linear-beam">\n'
        "\t\t\t<density>1</density>\n\t\t\t<E>10</E>\n\t\t\t<G>4</G>\n"
        "\t\t\t<A>1</A>\n\t\t\t<A1>0.8</A1>\n\t\t\t<A2>0.7</A2>\n"
        "\t\t\t<I1>0.05</I1>\n\t\t\t<I2>0.08</I2>\n\t\t</material>"
    )

    def load(name, node_set, dof, value):
        return (
            f'\t\t<nodal_load name="{name}" node_set="{node_set}" type="nodal_load">\n'
            f"\t\t\t<relative>0</relative>\n\t\t\t<dof>{dof}</dof>\n"
            f'\t\t\t<scale lc="1">{value:g}</scale>\n\t\t</nodal_load>'
        )

    loads = [
        load("f2y", "tip2", "y", 0.16), load("f2z", "tip2", "z", -0.24),
        load("m2u", "tip2", "u", 0.16), load("m2w", "tip2", "w", 0.24),
        load("f3x", "tip3", "x", 0.24), load("f3y", "tip3", "y", -0.16),
        load("m3u", "tip3", "u", 0.08), load("m3v", "tip3", "v", 0.16), load("m3w", "tip3", "w", 0.16),
    ]  # fmt: skip
    text = deck(
        inspect.cleandoc(beam_cantilever_3d.__doc__),
        [
            control(steps=10, dt=0.1).replace(
                "<symmetric_stiffness>symmetric</symmetric_stiffness>",
                "<symmetric_stiffness>non-symmetric</symmetric_stiffness>",
            ),
            section("Material", material),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="line2" name="Straight2">\n{line2}\n\t\t</Elements>',
                f'\t\t<Elements type="line3" name="Straight3">\n{line3}\n\t\t</Elements>',
                nodeset("clamped", (1, 6)),
                nodeset("tip2", (5,)),
                nodeset("tip3", (10,)),
            ),
            section(
                "MeshDomains",
                '\t\t<BeamDomain name="Straight2" mat="wire" type="linear-beam"/>',
                '\t\t<BeamDomain name="Straight3" mat="wire" type="linear-beam"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="clamped" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp" node_set="clamped" type="zero rotation">\n'
                "\t\t\t<u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof>\n\t\t</bc>",
            ),
            section("Loads", *loads),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            section(
                "Output",
                '\t\t<plotfile type="febio">\n'
                + "".join(
                    f'\t\t\t<var type="{name}"/>\n'
                    for name in (
                        "displacement", "rotation", "beam stress", "beam stress couple", "beam strain",
                        "beam curvature",
                    )
                )
                + "\t\t</plotfile>",
                '\t\t<logfile>\n\t\t\t<node_data data="ux;uy;uz" delim=","/>\n\t\t</logfile>',
            ),
        ],
    )
    return text


def beam_cantilever_curves(dynamic=False):
    """FEBio's beam with load curves on the constants of its section.

    The two cantilevers of bm_cantilever_3d (line2 and line3, clamped, a
    force and a moment at each tip on a ramp over ten steps), with each
    constant of the section on a load curve of its own. FEBio sets a
    parameter with a load curve to the value of the input times the curve
    at the time being solved, before every time step
    (FESolver::InitStep, FEModel::EvaluateLoadParameters).

    - E steps from 1 to 0.75 between t = 0.5 and 0.51 (the step of the
      modulus at release of the simple nitinol level): the beam gives way
      at t = 0.6 under the same load.
    - G rises linearly from 1 to 1.3; A1 and A2 fall from 1 to 0.8 and
      0.9.
    - Static only: A from 1 to 1.2, I1 from 1 to 0.7, I2 from 1 to 1.1.
      In the dynamic case they are constant, since the mass reads them.

    `{analysis}`, ten time steps of 0.1; the dynamic case has density 1 and
    the tips start from rest. The stiffness of the beam is not symmetric:
    made with a FEBio build with MKL (Pardiso), as bm_cantilever_3d.
    """
    base = beam_cantilever_3d()
    analysis = "DYNAMIC" if dynamic else "STATIC"
    curves = {"E": (2, [(0, 1), (0.5, 1), (0.51, 0.75), (1, 0.75)]), "G": (3, [(0, 1), (1, 1.3)]),
              "A1": (4, [(0, 1), (1, 0.8)]), "A2": (5, [(0, 1), (1, 0.9)])}  # fmt: skip
    if not dynamic:
        curves |= {"A": (6, [(0, 1), (1, 1.2)]), "I1": (7, [(0, 1), (1, 0.7)]), "I2": (8, [(0, 1), (1, 1.1)])}
    text = base
    for name, (cid, _) in curves.items():
        old = f"<{name}>"
        assert text.count(old) == 1, name
        text = text.replace(old, f'<{name} lc="{cid}">')
    extra = "".join("\n" + load_curve(cid, pts) for cid, pts in curves.values())
    old = "\t\t</load_controller>\n\t</LoadData>"
    assert text.count(old) == 1
    text = text.replace(old, "\t\t</load_controller>" + extra + "\n\t</LoadData>")
    if dynamic:
        text = text.replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>")
    comment_start, comment_end = text.index("<!--\n") + 5, text.index("\n\nGenerated by")
    doc = inspect.cleandoc(beam_cantilever_curves.__doc__).replace("{analysis}", analysis.capitalize())
    return text[:comment_start] + doc + text[comment_end:]


def beam_body_force():
    """FEBio's beam under a constant body force.

    The two cantilevers of bm_cantilever_3d (line2 and line3, clamped,
    density 1, area 1) without their tip loads, under a `const` body load
    of 0.002 in y and -0.001 in z on every part, ramped over the run.
    FEBio's beam adds the body force to the residual where its solids,
    shells and trusses subtract theirs, so these beams move to +y and -z,
    and a solid under the same load to -y and +z.

    Made with a FEBio build with MKL (Pardiso), as bm_cantilever_3d.
    """
    text = beam_cantilever_3d()
    start, end = text.index("\t<Loads>"), text.index("\t</Loads>")
    load = """\t<Loads>
\t\t<body_load name="weight" type="const">
\t\t\t<x>0</x>
\t\t\t<y lc="1">0.002</y>
\t\t\t<z lc="1">-0.001</z>
\t\t</body_load>
"""
    text = text[:start] + load + text[end:]
    comment_start, comment_end = text.index("<!--\n") + 5, text.index("\n\nGenerated by")
    return text[:comment_start] + inspect.cleandoc(beam_body_force.__doc__) + text[comment_end:]


def beam_static_after_dynamic():
    """FEBio's beam in a static step between two dynamic ones.

    The two cantilevers of bm_cantilever_3d (line2 and line3, clamped,
    density 1), the tip forces and moments on a ramp to t = 0.5 and held
    after it:

    - step 1, DYNAMIC, five time steps of 0.1: the loads come on and the
      beams swing;
    - step 2, STATIC, five time steps of 0.1: the beams settle in
      equilibrium under the held loads. FEBio's predictor still runs on
      the nodes (FESolidSolver2::PrepStep), the translations and the
      angular velocity and acceleration of a beam node alike, and no
      inertial force acts;
    - step 3, DYNAMIC, five time steps of 0.1: it starts from the velocity
      and acceleration the predictor left.

    Made with a FEBio build with MKL (Pardiso), as bm_cantilever_3d.
    """
    text = beam_cantilever_3d()
    start, end = text.index("\t<Control>"), text.index("\t</Control>") + len("\t</Control>")
    control = text[start:end].replace("<time_steps>10</time_steps>", "<time_steps>5</time_steps>")
    steps = "\t<Step>\n"
    for k, analysis in enumerate(("DYNAMIC", "STATIC", "DYNAMIC"), start=1):
        body = "\n".join("\t" + line for line in control.replace("STATIC", analysis).split("\n"))
        steps += f'\t\t<step id="{k}" name="step{k}">\n{body}\n\t\t</step>\n'
    steps += "\t</Step>"
    text = text[:start] + text[end + 1 :]
    old = "\t<LoadData>"
    assert text.count(old) == 1
    text = text.replace(old, steps + "\n" + old)
    old = "<pt>0,0</pt>\n\t\t\t\t<pt>1,1</pt>"
    assert text.count(old) == 1, "load curve"
    text = text.replace(old, "<pt>0,0</pt>\n\t\t\t\t<pt>0.5,1</pt>\n\t\t\t\t<pt>1.5,1</pt>")
    comment_start, comment_end = text.index("<!--\n") + 5, text.index("\n\nGenerated by")
    return text[:comment_start] + inspect.cleandoc(beam_static_after_dynamic.__doc__) + text[comment_end:]


def beam_spun_arm():
    """FEBio's beam in a dynamic step, spun about its base.

    A flexible arm of four line2 `linear-beam` elements along x, length 2
    (density 1, E = 1000, G = 500, A = 1, A1 = A2 = 0.8, I1 = 0.01,
    I2 = 0.02). Its base is held, and turned about y by a `prescribed
    rotation` on a load controller of type "math", 0.5*t*t: 2 radians by
    t = 2, at a rate that grows with time. The other two rotation
    components of the base are fixed. A nodal force of 0.02 in y at the tip
    acts from t = 0, out of the plane of the spin, so the arm also bends
    and twists out of that plane and starts with an acceleration. Dynamic
    analysis, 200 steps of 0.01, FEBio's default time integration.

    The setting of suite problem bt04 in small: there the motion is in one
    plane and runs for 3600 steps, the last third of which amplifies
    round-off (two FEBio builds differ there). This one exercises the
    inertia of the beam (the rate of angular momentum of the sections and
    its tangent), FEBio's update of the angular velocity and acceleration
    of the nodes, a prescribed rotation and the math controller.

    Made with a FEBio build with MKL (Pardiso), as bm_cantilever_3d. The
    plot file is stored with the reference.
    """
    node_rows = "\n".join(f'\t\t\t<node id="{k + 1}">{0.5 * k:g},0,0</node>' for k in range(5))
    elem_rows = "\n".join(f'\t\t\t<elem id="{k + 1}">{k + 1},{k + 2}</elem>' for k in range(4))
    material = (
        '\t\t<material id="1" name="arm" type="linear-beam">\n'
        "\t\t\t<density>1</density>\n\t\t\t<E>1000</E>\n\t\t\t<G>500</G>\n"
        "\t\t\t<A>1</A>\n\t\t\t<A1>0.8</A1>\n\t\t\t<A2>0.8</A2>\n"
        "\t\t\t<I1>0.01</I1>\n\t\t\t<I2>0.02</I2>\n\t\t</material>"
    )
    return deck(
        inspect.cleandoc(beam_spun_arm.__doc__),
        [
            control("DYNAMIC", steps=200, dt=0.01).replace(
                "<symmetric_stiffness>symmetric</symmetric_stiffness>",
                "<symmetric_stiffness>non-symmetric</symmetric_stiffness>",
            ),
            section("Material", material),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="line2" name="Arm">\n{elem_rows}\n\t\t</Elements>',
                nodeset("base", (1,)),
                nodeset("tip", (5,)),
            ),
            section("MeshDomains", '\t\t<BeamDomain name="Arm" mat="arm" type="linear-beam"/>'),
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="base" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp" node_set="base" type="zero rotation">\n'
                "\t\t\t<u_dof>1</u_dof><v_dof>0</v_dof><w_dof>1</w_dof>\n\t\t</bc>",
                '\t\t<bc name="spin" node_set="base" type="prescribed rotation">\n'
                '\t\t\t<dof>v</dof>\n\t\t\t<value lc="1">1</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<nodal_load name="side" node_set="tip" type="nodal_load">\n'
                "\t\t\t<relative>0</relative>\n\t\t\t<dof>y</dof>\n"
                "\t\t\t<scale>0.02</scale>\n\t\t</nodal_load>",
            ),
            section(
                "LoadData",
                '\t\t<load_controller id="1" type="math">\n\t\t\t<math>0.5*t*t</math>\n\t\t</load_controller>',
            ),
            section(
                "Output",
                '\t\t<plotfile type="febio">\n'
                + "".join(
                    f'\t\t\t<var type="{name}"/>\n'
                    for name in (
                        "displacement", "nodal velocity", "nodal acceleration", "rotation", "beam stress",
                        "beam stress couple", "beam strain", "beam curvature",
                    )
                )
                + "\t\t</plotfile>",
                "\t\t<logfile>\n"
                '\t\t\t<node_data data="ux;uy;uz" delim=","/>\n'
                '\t\t\t<node_data data="vx;vy;vz" delim=","/>\n'
                "\t\t</logfile>",
            ),
        ],
    )


def surface_reaction_block():
    """The plot variable `surface reaction force` on a fixed face.

    A neo-Hookean block of 2 x 2 x 2 hex8 (E = 1, v = 0.3, density = 2) with
    its bottom face held by prescribed displacements of zero. A nodal force
    of 0.004 in z on each of the nine top nodes and a body force of type
    "const" of 0.02 per unit mass in x ramp up over ten static steps. Both
    are dead loads, so the bottom face carries all of them: FEBio applies a
    body force f as -density f, a load of -0.02 x 2 x 8 = -0.32 in x, and
    the top carries 0.036 in z. FEBio reports as the reaction of a node the
    load its neighbors put on it (minus its internal force), so the sum
    over the face is the applied load, (-0.32, 0, 0.036) times the load
    curve.

    The face is held by `prescribed displacement` and not by `zero
    displacement` because FEBio keeps a reaction only where a component has
    an equation number: at a fixed component the nodal reaction it reports
    is zero, and so is the sum over a fixed face.

    The plot file asks for `surface reaction force` on the surface "bottom"
    (FEPlotNetSurfaceReactionForce: the sum of the nodal reaction loads over
    the nodes of the surface, one vector per surface) and on the surface
    "side", the face x = 0, which shares an edge with the bottom face: its
    sum has the reactions of the three held nodes of that edge and the
    nodal loads FEBio reports at its free nodes. The log has the reaction
    of every node, in double precision.
    """
    grid = Grid((2, 2, 2), (2, 2, 2))
    return deck(
        inspect.cleandoc(surface_reaction_block.__doc__),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 2})),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                nodeset("base", grid.face_nodes(2, 0)),
                nodeset("top", grid.face_nodes(2, 1)),
                surface("bottom", grid.face_quads(2, 0)),
                surface("side", grid.face_quads(0, 0)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                *(
                    f'\t\t<bc name="hold{d}" node_set="base" type="prescribed displacement">\n'
                    f"\t\t\t<dof>{d}</dof>\n\t\t\t<value>0</value>\n"
                    "\t\t\t<relative>0</relative>\n\t\t</bc>"
                    for d in "xyz"
                ),
            ),
            section(
                "Loads",
                '\t\t<nodal_load name="lift" node_set="top" type="nodal_load">\n'
                "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
                '\t\t\t<scale lc="1">0.004</scale>\n\t\t</nodal_load>',
                '\t\t<body_load name="push" type="const">\n'
                '\t\t\t<x lc="1">0.02</x>\n\t\t\t<y>0</y>\n\t\t\t<z>0</z>\n'
                "\t\t</body_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            section(
                "Output",
                '\t\t<plotfile type="febio">\n'
                '\t\t\t<var type="displacement"/>\n'
                '\t\t\t<var type="reaction forces"/>\n'
                '\t\t\t<var type="surface reaction force" surface="bottom"/>\n'
                '\t\t\t<var type="surface reaction force" surface="side"/>\n'
                "\t\t</plotfile>",
                "\t\t<logfile>\n"
                '\t\t\t<node_data data="ux;uy;uz" delim=","/>\n'
                '\t\t\t<node_data data="Rx;Ry;Rz" delim=","/>\n'
                "\t\t</logfile>",
            ),
        ],
    )


def tet4_damped_block():
    """Mass of tet4 solids: a dynamic step with mass damping and a body force.

    The distorted cube of references/small_meshes/tet4_block.feb, six
    neo-Hookean tet4 (E = 1, v = 0.3, density = 2), bottom face fixed. A
    nodal force of 0.01 in z on each of the four top nodes is stepped on at
    t = 0, a body force of type "const" of 0.05 per unit mass in x acts from
    t = 0 as well, and mass damping has C = 1. Dynamic analysis, 100 steps
    of 0.1. The block rings and settles towards the static state.

    tet4 has FEBio's default rule of one integration point (FE_TET4G1), so
    every entry of an element's mass is density V / 16
    (FEElasticSolidDomain::MassMatrix), which is not the textbook consistent
    mass of a linear tetrahedron. The inertia, the damping and the body force
    all act through that mass here. The dynamic tet4 problems of the suite
    are fluid, biphasic or rigid.
    """
    nodes = [
        (0, 0, 0), (1, 0, 0), (1.1, 1, 0), (0, 0.9, 0),
        (0.05, 0, 1), (1, 0.1, 1.1), (1, 1, 1), (0, 1, 0.95),
    ]  # fmt: skip
    tets = [(1, 2, 3, 7), (1, 3, 4, 7), (1, 4, 8, 7), (1, 8, 5, 7), (1, 5, 6, 7), (1, 6, 2, 7)]
    node_rows = "\n".join(
        f'\t\t\t<node id="{i + 1}">{x:g},{y:g},{z:g}</node>' for i, (x, y, z) in enumerate(nodes)
    )
    elem_rows = "\n".join(
        f'\t\t\t<elem id="{i + 1}">{",".join(map(str, t))}</elem>' for i, t in enumerate(tets)
    )
    return deck(
        inspect.cleandoc(tet4_damped_block.__doc__),
        [
            control("DYNAMIC", steps=100, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 2})),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="tet4" name="Part1">\n{elem_rows}\n\t\t</Elements>',
                nodeset("bottom", (1, 2, 3, 4)),
                nodeset("top", (5, 6, 7, 8)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<nodal_load name="lift" node_set="top" type="nodal_load">\n'
                "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
                '\t\t\t<scale lc="1">0.01</scale>\n\t\t</nodal_load>',
                '\t\t<body_load name="push" type="const">\n'
                '\t\t\t<x lc="1">0.05</x>\n\t\t\t<y>0</y>\n\t\t\t<z>0</z>\n'
                "\t\t</body_load>",
                '\t\t<body_load elem_set="Part1" type="mass damping">\n'
                "\t\t\t<C>1</C>\n\t\t</body_load>",
            ),
            section("LoadData", load_curve(1, [(0, 1), (10, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<node_data data="vx;vy;vz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def _facet_surface(name, facets):
    """A <Surface> of quad4 and tri3 facets, each by its number of nodes."""
    rows = "\n".join(
        f'\t\t\t<{"tri3" if len(f) == 3 else "quad4"} id="{i + 1}">{",".join(map(str, f))}</{"tri3" if len(f) == 3 else "quad4"}>'
        for i, f in enumerate(facets)
    )
    return f'\t\t<Surface name="{name}">\n{rows}\n\t\t</Surface>'


def tri3_shell_pressure(mixed=False, bottom=False):
    """Pressure on tri3 facets of a shell: {how}.

    The curved sheet of sh_tri3_patch (z = 0.2 x^2 + 0.1 x y over the unit
    square, 3 x 3 cells, neo-Hookean with E = 1 and v = 0.3, thickness 0.1,
    the edge x = 0 clamped on both faces), under a follower pressure of
    1e-3 on every facet, ramped over ten static steps. {what}

    A pressure on a facet is the load of FEPressureLoad integrated by
    FESurface with the facet's own rule, three points for a tri3
    (FETri3G3). The sheet bends by about a third of its size, so the load
    follows the facets and its stiffness matters to the iteration.
    """
    n = 3
    sheet = Sheet((n, n), lambda u, v: (u, v, 0.2 * u * u + 0.1 * u * v))
    quads, triangles = [], []
    for e, c in sheet.elems.items():
        if mixed and (e - 1) % n == 0:  # the column of cells at the clamped edge stays quad4
            quads.append(list(c))
        else:
            triangles.append([c[0], c[1], c[2]])
            triangles.append([c[0], c[2], c[3]])
    node_rows = "\n".join(
        f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in sheet.nodes.items()
    )

    def elements(kind, part, cells, first):
        rows = "\n".join(f'\t\t\t<elem id="{first + k}">{",".join(map(str, t))}</elem>' for k, t in enumerate(cells))
        return f'\t\t<Elements type="{kind}" name="{part}">\n{rows}\n\t\t</Elements>'

    def domain(part):
        return (
            f'\t\t<ShellDomain name="{part}" mat="m" type="elastic-shell">\n'
            "\t\t\t<shell_thickness>0.1</shell_thickness>\n\t\t</ShellDomain>"
        )

    blocks, domains = [], []
    if quads:
        blocks.append(elements("quad4", "Quads", quads, 1))
        domains.append(domain("Quads"))
    blocks.append(elements("tri3", "Part1", triangles, 1 + len(quads)))
    domains.append(domain("Part1"))
    if mixed:
        how = "tri3 and quad4 facets on one surface"
        what = (
            "The three cells at the clamped edge are quad4 shells and the other six are cut into\n"
            "two tri3 each; one surface holds the 3 quad4 and the 12 tri3 facets."
        )
    elif bottom:
        how = "on the back face (shell_bottom)"
        what = (
            "The 18 tri3 facets are loaded on the back face of the shell (shell_bottom = 1), where\n"
            "the load acts on the shell displacement and its sign is reversed."
        )
    else:
        how = "on the front face"
        what = "The 18 tri3 facets are loaded on the front face."
    doc = inspect.cleandoc(tri3_shell_pressure.__doc__).format(how=how, what=what)
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 2})),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                *blocks,
                nodeset("clamped", sheet.edge(lambda i, j: i == 0)),
                _facet_surface("loaded", quads + triangles),
            ),
            section("MeshDomains", *domains),
            section(
                "Boundary",
                '\t\t<bc name="clamp_front" node_set="clamped" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp_back" node_set="clamped" type="zero shell displacement">\n'
                "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<surface_load name="inflate" surface="loaded" type="pressure">\n'
                '\t\t\t<pressure lc="1">1e-3</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                f"\t\t\t<shell_bottom>{int(bottom)}</shell_bottom>\n\t\t</surface_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


def tet4_pressure_block():
    """Pressure on the tri3 faces of tet4 solids.

    The distorted cube of bk_tet4_mass_damping, six neo-Hookean tet4 (E = 1,
    v = 0.3), bottom face fixed, under a follower pressure of 0.05 on the two
    triangles of its top face, ramped over ten static steps. A positive
    pressure pushes against the outward normal, so the block is compressed
    by about 5 percent and its top face tilts with the distortion.
    """
    nodes = [
        (0, 0, 0), (1, 0, 0), (1.1, 1, 0), (0, 0.9, 0),
        (0.05, 0, 1), (1, 0.1, 1.1), (1, 1, 1), (0, 1, 0.95),
    ]  # fmt: skip
    tets = [(1, 2, 3, 7), (1, 3, 4, 7), (1, 4, 8, 7), (1, 8, 5, 7), (1, 5, 6, 7), (1, 6, 2, 7)]
    node_rows = "\n".join(f'\t\t\t<node id="{i + 1}">{x:g},{y:g},{z:g}</node>' for i, (x, y, z) in enumerate(nodes))
    elem_rows = "\n".join(f'\t\t\t<elem id="{i + 1}">{",".join(map(str, t))}</elem>' for i, t in enumerate(tets))
    return deck(
        inspect.cleandoc(tet4_pressure_block.__doc__),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="tet4" name="Part1">\n{elem_rows}\n\t\t</Elements>',
                nodeset("bottom", (1, 2, 3, 4)),
                # The faces of tets (1,5,6,7) and (1,8,5,7) opposite node 1, outward normal up.
                _facet_surface("top", [(5, 6, 7), (5, 7, 8)]),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<surface_load name="press" surface="top" type="pressure">\n'
                '\t\t\t<pressure lc="1">0.05</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n\t\t</surface_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


def element_set_loads():
    """Body loads on element sets that are half of a part.

    Two neo-Hookean hex8 (density 1.5) stacked in z as ONE part, with
    symmetry planes and a tension stepped onto the top face, dynamic. Mass
    damping C = 2 names an element set that holds only the lower element,
    and a body force of type "const", ramped to (0, 0, 0.1), one that holds
    only the upper. FEBio keeps the domains of an element set, not its
    elements (FEBodyLoad::SetDomainList), so both loads act on the whole
    part: this input gives what the same loads on Part1 give.
    """
    grid = Grid((1, 1, 2), (1, 1, 2))
    sets, bcs = _block_bcs(grid)
    return deck(
        inspect.cleandoc(element_set_loads.__doc__),
        [
            control("DYNAMIC", steps=40, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean", {"density": 1.5})),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *sets,
                surface("top", grid.face_quads(2, 1)),
                '\t\t<ElementSet name="lower">1</ElementSet>',
                '\t\t<ElementSet name="upper">2</ElementSet>',
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section("Boundary", *bcs),
            section(
                "Loads",
                '\t\t<surface_load name="pull" surface="top" type="pressure">\n'
                '\t\t\t<pressure lc="1">-0.05</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t</surface_load>",
                '\t\t<body_load name="damping" elem_set="lower" type="mass damping">\n'
                "\t\t\t<C>2</C>\n\t\t</body_load>",
                '\t\t<body_load name="weight" elem_set="upper" type="const">\n'
                '\t\t\t<x>0</x>\n\t\t\t<y>0</y>\n\t\t\t<z lc="2">0.1</z>\n\t\t</body_load>',
            ),
            section("LoadData", load_curve(1, [(0, 1), (20, 1)]), load_curve(2, [(0, 0), (2, 1), (20, 1)])),
            output(
                '<node_data data="uz;vz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


# Curves of lc_extend_modes: (interpolate, extend, points). Each is sampled
# by FEBio before, within and after the times of its points.
_LC_SMOOTH_POINTS = [(0.2, 0.1), (0.3, 0.6), (0.45, 0.5), (0.6, 1.1)]
EXTEND_CURVES = [
    *[
        (interpolate, extend, _LC_SMOOTH_POINTS)
        for extend in ("EXTRAPOLATE", "REPEAT", "REPEAT OFFSET")
        for interpolate in ("LINEAR", "STEP", "SMOOTH", "SMOOTH STEP")
    ],
    ("SMOOTH", "CONSTANT", _LC_SMOOTH_POINTS),
    # Three points and two points: PointCurve::value has a branch for each.
    ("SMOOTH", "EXTRAPOLATE", [(0.2, 0.1), (0.4, 0.7), (0.6, 0.4)]),
    ("SMOOTH", "REPEAT OFFSET", [(0.2, 0.1), (0.6, 0.9)]),
    # Points out of time order, as one curve of Dilation_Mitral.feb has them
    # (model repository, project 134). FEBio does not sort them.
    ("LINEAR", "CONSTANT", [(0, 0), (0.999, 0), (0.1, 1), (1.4, 1.5)]),
]


def load_curve_extend_modes():
    """Load curves outside the times of their points: FEBio's extend modes.

    A column of three hex8. The x displacement of each of its 16 nodes is
    prescribed as 0.001 times a load curve of its own, so the log of ux is a
    table of what FEBio's PointCurve::value returns for 16 curves at the 30
    times 0.05, 0.1, ... 1.5: before, between and after their points. The
    curves: EXTRAPOLATE, REPEAT and REPEAT OFFSET, each with LINEAR, STEP,
    SMOOTH and SMOOTH STEP interpolation, on four points from t = 0.2 to
    0.6; SMOOTH with CONSTANT; SMOOTH on three points and on two; and one
    curve whose points are not in time order, which FEBio does not sort.
    The y and z displacements are free except at the base.
    """
    grid = Grid((1, 1, 3), (1, 1, 3))
    ids = sorted(grid.nodes)
    assert len(ids) == len(EXTEND_CURVES)
    sets = [nodeset("base", grid.face_nodes(2, 0))] + [nodeset(f"n{i}", [i]) for i in ids]
    bcs = [
        '\t\t<bc name="hold" node_set="base" type="zero displacement">\n'
        "\t\t\t<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
    ] + [
        f'\t\t<bc name="curve{i}" node_set="n{i}" type="prescribed displacement">\n'
        f'\t\t\t<dof>x</dof>\n\t\t\t<value lc="{i}">0.001</value>\n'
        "\t\t\t<relative>0</relative>\n\t\t</bc>"
        for i in ids
    ]
    curves = [
        load_curve(i, points, interpolate).replace("<extend>CONSTANT</extend>", f"<extend>{extend}</extend>")
        for i, (interpolate, extend, points) in zip(ids, EXTEND_CURVES)
    ]
    return deck(
        inspect.cleandoc(load_curve_extend_modes.__doc__),
        [
            control(steps=30, dt=0.05),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section("Mesh", grid.nodes_xml("Object1"), grid.elems_xml("Part1"), *sets),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section("Boundary", *bcs),
            section("LoadData", *curves),
            output('<node_data data="ux" delim=","/>'),
        ],
    )


def modulus_step_block():
    """A material parameter on a load curve: the effective-modulus device law.

    One neo-Hookean hex8 under a constant tension of 0.05 on the top face.
    Young's modulus follows a load curve: 1 until t = 0.5, then 0.25, the
    step in modulus used for the frame in Zelonis et al. (arXiv 2507.06337).
    The stretch grows when the modulus drops.
    """
    grid = Grid((1, 1, 1), (1, 1, 1))
    sets, bcs = _block_bcs(grid)
    return deck(
        docstring(modulus_step_block),
        [
            control(steps=10, dt=0.1),
            section(
                "Material",
                material_xml(1, "m", "neo_hookean", {"E": "@LC2@"}).replace(
                    "<E>@LC2@</E>", '<E lc="2">1</E>'
                ),
            ),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *sets,
                surface("top", grid.face_quads(2, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section("Boundary", *bcs),
            section(
                "Loads",
                '\t\t<surface_load name="pull" surface="top" type="pressure">\n'
                '\t\t\t<pressure lc="1">-0.05</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t</surface_load>",
            ),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (0.2, 1), (1, 1)]),
                load_curve(2, [(0, 1), (0.5, 1), (0.6, 0.25), (1, 0.25)]),
            ),
            output(
                f'<node_data data="ux;uy;uz" delim=",">{grid.nid(1, 1, 1)}</node_data>',
                f'<element_data data="{F_VARS}" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def contact_potential_patch(doc=None, kc="<kc>1e-2</kc>", curves=()):
    """Two blocks brought together under the contact potential.

    The setup of suite problem co62 on a small generated mesh: a fixed lower
    block (3x3x1 hex8) and an upper block (2x2x1, so the surface meshes do not
    match) lowered onto it. Contact potential parameters are those of co62.
    Logged: the reaction force on the driven face and the top block's stress.
    Node ids are kept contiguous: a log record addressed by node set reports
    internal node numbers, which match the ids only when they are contiguous.
    Self-contact of a single folded surface is the next case to add.
    """
    lower = Grid((3, 3, 1), (3, 3, 1))
    upper = Grid(
        (2, 2, 1), (2, 2, 1), origin=(0.5, 0.5, 1.6), first_node=33, first_elem=10
    )
    return deck(
        doc or docstring(contact_potential_patch),
        [
            control(
                steps=20,
                dt=0.05,
                extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n",
            ),
            section(
                "Material",
                material_xml(1, "bottom", "neo_hookean"),
                material_xml(2, "top", "neo_hookean"),
            ),
            section(
                "Mesh",
                lower.nodes_xml("Lower"),
                upper.nodes_xml("Upper"),
                lower.elems_xml("PartLower"),
                upper.elems_xml("PartUpper"),
                nodeset("lower_base", lower.face_nodes(2, 0)),
                nodeset("upper_top", upper.face_nodes(2, 1)),
                surface("primary", upper.face_quads(2, 0)),
                surface("secondary", lower.face_quads(2, 1)),
                '\t\t<SurfacePair name="pair">\n\t\t\t<primary>primary</primary>\n'
                "\t\t\t<secondary>secondary</secondary>\n\t\t</SurfacePair>",
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="PartLower" mat="bottom"/>',
                '\t\t<SolidDomain name="PartUpper" mat="top"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="lower_base" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="fixxy" node_set="upper_top" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                '\t\t<bc name="push" node_set="upper_top" type="prescribed displacement">\n'
                '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">-0.5</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Contact",
                '\t\t<contact name="potential" surface_pair="pair" type="contact potential">\n'
                f"\t\t\t{kc}\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.3</R_in>\n"
                "\t\t\t<R_out>0.5</R_out>\n\t\t\t<R0_min>0</R0_min>\n"
                "\t\t\t<w_tol>0</w_tol>\n\t\t</contact>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)]), *curves),
            output(
                '<node_data data="uz;Rz" delim="," node_set="upper_top"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="PartUpper"/>',
            ),
        ],
    )


def contact_potential_w_tol():
    """The normal test of the contact potential, as a test of element pairs.

    The two blocks of bk_contact_potential_patch with `w_tol` 0.97. FEBio
    makes an element of the lower surface an active element of an element of
    the upper (primary) surface when one pair of their integration points is
    within R_out and the unit vector between the two has a component of at
    least `w_tol` along the normal at the primary point; every point pair of
    an active element pair is then summed (FEContactPotential::Update,
    ElementForce). The surface meshes do not match (2 x 2 facets over
    3 x 3), so within an element pair some point pairs are nearly along the
    normal and others are not: at 0.97 most point pairs fail the test on
    their own while their element pair is active. A test per point pair
    gives another model, which does not reach the end of this input.
    """
    text = contact_potential_patch(inspect.cleandoc(contact_potential_w_tol.__doc__))
    assert text.count("<w_tol>0</w_tol>") == 1
    return text.replace("<w_tol>0</w_tol>", "<w_tol>0.97</w_tol>")


def contact_potential_r0_min():
    """The reference distance of the contact potential, as a test of point pairs.

    The two blocks of bk_contact_potential_patch with `R_out` 0.59 and
    `R0_min` 0.62. The blocks start 0.6 apart. The nearest integration points
    of the two surfaces are 0.61 apart in the reference configuration, less
    than `R0_min`, and the next ones 0.78 or more. An element pair becomes active
    once two points at least `R0_min` apart in the reference configuration
    are within `R_out`. FEBio 4.13.0 then sums every point pair of the two
    elements, the near ones suddenly and at a short distance; FEBio develop
    since its commit f1a2b86 leaves out each point pair closer than `R0_min`
    in the reference configuration (FEContactPotential::ElementForce and
    ElementStiffness). With the rule per element pair alone (FEBio develop
    at a2a2bdac) this input stops in its twelfth time step.
    """
    text = contact_potential_patch(inspect.cleandoc(contact_potential_r0_min.__doc__))
    for old, new in (("<R_out>0.5<", "<R_out>0.59<"), ("<R0_min>0<", "<R0_min>0.62<")):
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


def contact_potential_higher_order(facets="quad4"):
    """The contact gap with the higher-order integration rule.

    The two blocks of bk_contact_potential_patch with `integration_rule` 1
    (16 integration points on a quad4 facet, 7 on a tri3) and `contact gap`
    and `contact pressure` logged on the primary surface. FEBio sets the gap
    of a point while it builds the list of active element pairs, taking the
    points of a facet in the order of its integration rule
    (FEContactPotential::Update), so the gap of a facet depends on that order
    (FEQuad4G16, FETri3G7); nothing else here does.
    """
    doc = inspect.cleandoc(contact_potential_higher_order.__doc__)
    if facets == "tri3":
        doc += "\n\nThis copy has each quad4 facet of both surfaces cut into two tri3 facets."
    text = contact_potential_patch(doc)
    log = '<face_data data="contact gap;contact pressure" delim="," surface="primary"/>'
    for old, new in (("<w_tol>0</w_tol>", "<w_tol>0</w_tol>\n\t\t\t<integration_rule>1</integration_rule>"),
                     ("<logfile>", f"<logfile>\n\t\t\t{log}")):  # fmt: skip
        assert text.count(old) == 1
        text = text.replace(old, new)
    if facets == "tri3":

        def cut(m):
            k, (a, b, c, d) = 2 * int(m.group(1)), m.group(2).split(",")
            return f'<tri3 id="{k - 1}">{a},{b},{c}</tri3>\n\t\t\t<tri3 id="{k}">{a},{c},{d}</tri3>'

        text = re.sub(r'<quad4 id="(\d+)">([^<]*)</quad4>', cut, text)
    return text


def shell_self_contact_r0_min():
    """The reference distance and the normal test together, in self-contact.

    The folded strip of sh_self_contact_fold with `R_out` 1.5, `R0_min` 2.1
    and `w_tol` 0.5, for the first 20 of its 30 steps. The flaps start 2 mm
    apart, so the points that face each other are closer than `R0_min` in
    the reference configuration, and they alone come within `R_out` first.
    FEBio develop since its commit f1a2b86 leaves their pairs out in an
    active element pair too; with the rule per element pair alone (FEBio
    develop at a2a2bdac) this input stops after 12 steps.
    """
    text = shell_self_contact(inspect.cleandoc(shell_self_contact_r0_min.__doc__))
    for old, new in (("<R_out>0.5<", "<R_out>1.5<"), ("<R0_min>0<", "<R0_min>2.1<"), ("<w_tol>0.6<", "<w_tol>0.5<"),
                     ("<time_steps>30<", "<time_steps>20<")):  # fmt: skip
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


def contact_potential_ramped_kc():
    """The contact potential with kc on a load curve.

    The two blocks of bk_contact_potential_patch, pressed together in the
    same way, with the stiffness of the contact potential on a load curve:
    kc = 0.01 times a factor that rises linearly from 0.5 at t = 0 to 2.5 at
    t = 1, so it changes all through the time the blocks are in contact.
    FEBio derives the constants of the law from the current kc at every
    update, so the whole law scales with the curve.
    """
    return contact_potential_patch(
        inspect.cleandoc(contact_potential_ramped_kc.__doc__),
        kc='<kc lc="2">1e-2</kc>',
        curves=[load_curve(2, [(0, 0.5), (1, 2.5)])],
    )


# --------------------------------------------------------------------------
# Shell and device cases
# --------------------------------------------------------------------------
THICKNESS = 0.396  # mm, leaflet thickness of the mitral model


class Sheet:
    """A structured sheet of quad4 shell elements, mapped into 3D."""

    def __init__(self, n, mapping):
        self.n = n
        nu, nv = n
        self.nodes = {
            self.nid(i, j): mapping(i / nu, j / nv)
            for j, i in itertools.product(range(nv + 1), range(nu + 1))
        }
        self.elems = {}
        for e, (j, i) in enumerate(itertools.product(range(nv), range(nu)), start=1):
            self.elems[e] = [self.nid(i, j), self.nid(i + 1, j),
                             self.nid(i + 1, j + 1), self.nid(i, j + 1)]  # fmt: skip

    def nid(self, i, j):
        return 1 + i + (self.n[0] + 1) * j

    def edge(self, pred):
        nu, nv = self.n
        return [
            self.nid(i, j) for j in range(nv + 1) for i in range(nu + 1) if pred(i, j)
        ]

    def mesh_xml(self, part):
        nodes = "\n".join(
            f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>'
            for i, (x, y, z) in self.nodes.items()
        )
        elems = "\n".join(
            f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>'
            for i, c in self.elems.items()
        )
        return (
            f'\t\t<Nodes name="Object1">\n{nodes}\n\t\t</Nodes>\n'
            f'\t\t<Elements type="quad4" name="{part}">\n{elems}\n\t\t</Elements>'
        )

    def domain_xml(self, part, mat):
        """Shell domain and thickness data, written as in the mitral model."""
        domain = section(
            "MeshDomains",
            f'\t\t<ShellDomain name="{part}" mat="{mat}" type="elastic-shell">\n'
            "\t\t\t<shell_thickness>0</shell_thickness>\n"
            "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
        )
        t = ",".join([f"{THICKNESS:g}"] * 4)
        rows = "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in self.elems)
        data = section(
            "MeshData",
            f'\t\t<ElementData type="shell thickness" elem_set="{part}">\n{rows}\n\t\t</ElementData>',
        )
        return domain, data


def _dynamic_control(steps, dt):
    """Implicit dynamics with the solver settings of the mitral model."""
    return control(
        "DYNAMIC", steps=steps, dt=dt,
        extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n",
    )  # fmt: skip


def lee_sacks_shell_patch():
    """A Lee-Sacks shell patch under pressure, with the settings of the valve model.

    A flat 10 mm square of 6x6 quad4 elastic-shell elements, thickness
    0.396 mm, Lee-Sacks leaflet parameters, edges pinned. Pressure of 13.3 kPa
    (100 mmHg) ramped over 5 ms and held to 20 ms; implicit dynamics with mass
    damping C = 3000, as in the mitral model in this repository. The suite has
    no problem that puts this material on shells.
    """
    n = 6
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    edge = sheet.edge(lambda i, j: i in (0, n) or j in (0, n))
    center = sheet.nid(n // 2, n // 2)
    domain, data = sheet.domain_xml("Part1", "m")
    return deck(
        docstring(lee_sacks_shell_patch),
        [
            _dynamic_control(steps=100, dt=2e-4),
            section("Material", material_xml(1, "m", "lee_sacks")),
            section(
                "Mesh",
                sheet.mesh_xml("Part1"),
                nodeset("edge", edge),
                surface("face", list(sheet.elems.values())),
            ),
            domain,
            data,
            section(
                "Boundary",
                '\t\t<bc name="pin" node_set="edge" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<surface_load name="p" surface="face" type="pressure">\n'
                '\t\t\t<pressure lc="1">-13.3</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
                "\t\t</surface_load>",
                '\t\t<body_load elem_set="Part1" type="mass damping">\n'
                "\t\t\t<C>3000</C>\n\t\t</body_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (0.005, 1), (0.02, 1)])),
            output(
                f'<node_data data="ux;uy;uz" delim=",">{center}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def shell_annulus_map():
    """A Lee-Sacks shell patch whose boundary follows a per-node displacement map.

    The patch of `sh_lee_sacks_pressure`, static, with no load. Every boundary
    node is moved by its own displacement, written as three scalar NodeData
    maps (one per component) that a prescribed displacement names and one load
    curve scales: the boundary contracts in the plane and takes a saddle shape
    out of it. This is how the annulus motion of the FEBio FINESSE inputs is
    written (FEBio model repository, project 137). The x and y conditions
    name their map in a math expression, as those inputs do, and the z
    condition names it with type "map". The suite has no problem with a
    prescribed displacement from a nodal map.
    """
    n = 6
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    edge = sheet.edge(lambda i, j: i in (0, n) or j in (0, n))
    domain, data = sheet.domain_xml("Part1", "m")

    def move(x, y, _z):
        a, b = x - 5.0, y - 5.0
        return (-0.06 * a, -0.04 * b, 0.6 * (a * a - b * b) / 25.0)

    maps = []
    for k, axis in enumerate("xyz"):
        rows = "\n".join(
            f'\t\t\t<node lid="{i}">{move(*sheet.nodes[nid])[k]:.17g}</node>'
            for i, nid in enumerate(edge, start=1)
        )
        maps.append(
            f'\t\t<NodeData name="annulus_d{axis}" data_type="scalar" node_set="annulus">\n'
            f"{rows}\n\t\t</NodeData>"
        )
    data = data.replace("\t</MeshData>", "\n".join(maps) + "\n\t</MeshData>")
    assert "annulus_dz" in data
    bcs = [
        f'\t\t<bc name="annulus_{axis}" node_set="annulus" type="prescribed displacement">\n'
        f"\t\t\t<dof>{axis}</dof>\n"
        f'\t\t\t<value lc="1" type="{kind}">annulus_d{axis}</value>\n'
        "\t\t\t<relative>0</relative>\n\t\t</bc>"
        for axis, kind in zip("xyz", ("math", "math", "map"))
    ]
    return deck(
        docstring(shell_annulus_map),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "lee_sacks")),
            section("Mesh", sheet.mesh_xml("Part1"), nodeset("annulus", edge)),
            domain,
            data,
            section("Boundary", *bcs),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def _slide_line_patch(doc, target_fixed, interpolate="LINEAR"):
    """A clamped Lee-Sacks shell patch whose free edge is drawn to a curve.

    Leaflet: the 10 mm patch of `sh_lee_sacks_pressure`, 6x6 quad4 shells,
    clamped along y = 0. Its free edge (y = 10) is the primary line of a
    "slide-line" constraint. The secondary line is one edge of a second part,
    a strip of 8 quad4 shells that lies beyond the free edge, above the plane
    and curved. It is shorter than the free edge, so the nodes at both ends
    of the free edge project onto an end point of the curve and not onto the
    inside of a segment. The penalty is ramped from zero by a load curve, as
    in the FEBio FINESSE workflow, over ten static steps.
    """
    n, m = 6, 8
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    clamped = sheet.edge(lambda i, j: j == 0)
    free = [sheet.nid(i, n) for i in range(n + 1)]

    def curve(s, row):
        return (0.8 + 8.0 * s, 10.6 + 0.5 * math.sin(math.pi * s) + 1.5 * row,
                0.6 + 0.9 * math.sin(math.pi * s) + 0.3 * s)  # fmt: skip

    # Node and element IDs continue those of the leaflet: FEBio's log lists
    # nodes by their position in the mesh, which is then also their ID.
    first = (n + 1) ** 2 + 1
    tid = lambda i, row: first + i + (m + 1) * row  # noqa: E731
    strip_nodes = {tid(i, row): curve(i / m, row) for row in (0, 1) for i in range(m + 1)}
    strip_elems = {n * n + 1 + i: [tid(i, 0), tid(i + 1, 0), tid(i + 1, 1), tid(i, 1)] for i in range(m)}
    target = [tid(i, 0) for i in range(m + 1)]
    held = list(strip_nodes) if target_fixed else [tid(i, 1) for i in range(m + 1)]

    strip_mesh = (
        '\t\t<Nodes name="Object2">\n'
        + "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in strip_nodes.items())
        + '\n\t\t</Nodes>'
    )
    strip_elements = (
        '\t\t<Elements type="quad4" name="Strip">\n'
        + "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in strip_elems.items())
        + '\n\t\t</Elements>'
    )
    # FEBio wants every <Nodes> block before the first <Elements> block.
    nodes_xml, elements_xml = sheet.mesh_xml("Leaflet").split("\n\t\t<Elements", 1)
    elements_xml = "\t\t<Elements" + elements_xml

    def edge(name, ids):
        rows = "\n".join(
            f'\t\t\t<line2 id="{k}">{a},{b}</line2>' for k, (a, b) in enumerate(zip(ids[:-1], ids[1:]), start=1)
        )
        return f'\t\t<Edge name="{name}">\n{rows}\n\t\t</Edge>'

    def shell_domain(part):
        return (
            f'\t\t<ShellDomain name="{part}" mat="m" type="elastic-shell">\n'
            "\t\t\t<shell_thickness>0</shell_thickness>\n"
            "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>"
        )

    def thickness(part, count):
        t = ",".join([f"{THICKNESS:g}"] * 4)
        rows = "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in range(1, count + 1))
        return f'\t\t<ElementData type="shell thickness" elem_set="{part}">\n{rows}\n\t\t</ElementData>'

    def fix(name, node_set):
        return (
            f'\t\t<bc name="{name}" node_set="{node_set}" type="zero displacement">\n'
            "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>\n"
            f'\t\t<bc name="{name}_shell" node_set="{node_set}" type="zero shell displacement">\n'
            "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>"
        )

    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "lee_sacks")),
            section(
                "Mesh",
                nodes_xml,
                strip_mesh,
                elements_xml,
                strip_elements,
                edge("free_edge", free),
                edge("target_curve", target),
                nodeset("clamped", clamped),
                nodeset("held", held),
            ),
            section("MeshDomains", shell_domain("Leaflet"), shell_domain("Strip")),
            section("MeshData", thickness("Leaflet", n * n), thickness("Strip", m)),
            section("Boundary", fix("clamp", "clamped"), fix("hold", "held")),
            section(
                "Constraints",
                '\t\t<constraint name="free_edge_to_curve" type="slide-line">\n'
                "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0</tolerance>\n"
                '\t\t\t<penalty lc="1">4</penalty>\n'
                "\t\t\t<gaptol>0</gaptol>\n\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
                "\t\t\t<seg_up>0</seg_up>\n"
                "\t\t\t<primary>free_edge</primary>\n\t\t\t<secondary>target_curve</secondary>\n"
                "\t\t</constraint>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)], interpolate=interpolate)),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def slide_line_smooth_step():
    """A slide-line whose penalty follows a SMOOTH STEP load curve.

    `sl_fixed_curve` with the interpolation of its load curve changed, as in
    the slide-line inputs of the FEBio FINESSE workflow. The suite has no
    problem with this interpolation on a constraint parameter.
    """
    return _slide_line_patch(
        docstring(slide_line_smooth_step, _slide_line_patch), target_fixed=True, interpolate="SMOOTH STEP"
    )


def slide_line_fixed_curve():
    """A shell free edge drawn to a fixed curve by a slide-line.

    The curve is an edge of a strip whose nodes are all held, so only the
    leaflet deforms. The suite has no problem with a "slide-line".
    """
    return _slide_line_patch(docstring(slide_line_fixed_curve, _slide_line_patch), target_fixed=True)


def slide_line_moving_curve():
    """A shell free edge and a deformable curve drawn together by a slide-line.

    As `sl_fixed_curve`, but the strip is held along its far edge only, so
    the curve is pulled toward the leaflet as the leaflet is pulled toward
    it: the forces on the secondary line are exercised.
    """
    return _slide_line_patch(docstring(slide_line_moving_curve, _slide_line_patch), target_fixed=False)


def shell_patch_to_rigid_target(flip=0, facets="tri3", height=None):
    """A Lee-Sacks shell patch drawn onto a fixed rigid surface by sliding-elastic contact.

    The 10 mm patch of `sh_lee_sacks_pressure`, 6x6 quad4 shells, static,
    with its four edges pinned. Above it lies a curved surface of 200 tri3
    shells of "rigid body" material, fixed in all six components by a
    "rigid_fixed" entry. A "sliding-elastic" interface with the tension flag
    joins the patch (primary) to the surface (secondary): each integration
    point of the patch is projected along the patch normal onto the surface
    and drawn toward it by a penalty on the gap, which a load curve ramps
    from zero over ten steps. This is the shape enforcement of FEBio FINESSE
    (Laurence et al., Ann Biomed Eng 2025, doi 10.1007/s10439-024-03637-3)
    in small, with the settings of its public inputs (FEBio model
    repository, project 137). The suite has no problem with the tension flag.
    """
    n, m = 6, 10
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    edge = sheet.edge(lambda i, j: i in (0, n) or j in (0, n))

    def bump(x, y):
        a, b = (x - 5.0) / 5.0, (y - 5.0) / 5.0
        return 0.5 + 0.9 * math.exp(-1.5 * (a * a + b * b)) + 0.15 * a - 0.1 * a * b

    # `height` replaces the surface (generate_sliding_auglag.py: a target the
    # whole patch can reach); by default the bump above.
    height = height or bump

    first = (n + 1) ** 2 + 1
    tid = lambda i, j: first + i + (m + 1) * j  # noqa: E731
    # The surface overhangs the patch, and its grid is placed so that no
    # integration point of the patch projects onto an edge of a triangle:
    # there two facets are equally good and round-off would choose.
    span_x = lambda k: -1.13 + 12.3 * k / m  # noqa: E731
    span_y = lambda k: -0.87 + 12.1 * k / m  # noqa: E731
    target_nodes = {
        tid(i, j): (span_x(i), span_y(j), height(span_x(i), span_y(j))) for j in range(m + 1) for i in range(m + 1)
    }
    # Triangles ordered so that their normals point down, toward the patch:
    # FEBio's ray test accepts a facet only if its normal opposes the ray.
    triangles = []
    for j in range(m):
        for i in range(m):
            a, b, c, d = tid(i, j), tid(i + 1, j), tid(i + 1, j + 1), tid(i, j + 1)
            # A quad4 target facet is one bilinear patch (the target of the
            # synthetic FINESSE cases is the mesh of a simulation).
            triangles += [(a, c, b), (a, d, c)] if facets == "tri3" else [(a, d, c, b)]
    target_ids = range(n * n + 1, n * n + 1 + len(triangles))

    nodes_xml, elements_xml = sheet.mesh_xml("Leaflet").split("\n\t\t<Elements", 1)
    elements_xml = "\t\t<Elements" + elements_xml
    target_mesh = (
        '\t\t<Nodes name="Object2">\n'
        + "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in target_nodes.items())
        + "\n\t\t</Nodes>"
    )
    target_elements = (
        f'\t\t<Elements type="{facets}" name="Target">\n'
        + "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in zip(target_ids, triangles))
        + "\n\t\t</Elements>"
    )
    target_surface = (
        '\t\t<Surface name="target">\n'
        + "\n".join(
            f'\t\t\t<{facets} id="{k}">{",".join(map(str, c))}</{facets}>' for k, c in enumerate(triangles, start=1)
        )
        + "\n\t\t</Surface>"
    )
    t = ",".join([f"{THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Leaflet">\n'
        + "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in sheet.elems)
        + "\n\t\t</ElementData>"
    )
    return deck(
        docstring(shell_patch_to_rigid_target),
        [
            control(steps=10, dt=0.1),
            section(
                "Material",
                material_xml(1, "m", "lee_sacks"),
                '\t\t<material id="2" name="target" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>",
            ),
            section(
                "Mesh",
                nodes_xml,
                target_mesh,
                elements_xml,
                target_elements,
                nodeset("edge", edge),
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
                '\t\t<ShellDomain name="Target" mat="target">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n\t\t</ShellDomain>",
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
            section(
                "Contact",
                '\t\t<contact name="enforce" surface_pair="enforce" type="sliding-elastic">\n'
                "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0.1</tolerance>\n"
                "\t\t\t<gaptol>0</gaptol>\n"
                '\t\t\t<penalty lc="1">30</penalty>\n'
                "\t\t\t<auto_penalty>0</auto_penalty>\n\t\t\t<update_penalty>0</update_penalty>\n"
                "\t\t\t<two_pass>0</two_pass>\n\t\t\t<knmult>0</knmult>\n"
                "\t\t\t<search_tol>0.01</search_tol>\n"
                "\t\t\t<symmetric_stiffness>0</symmetric_stiffness>\n"
                "\t\t\t<search_radius>5</search_radius>\n\t\t\t<seg_up>0</seg_up>\n"
                "\t\t\t<tension>1</tension>\n"
                "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
                "\t\t\t<node_reloc>0</node_reloc>\n\t\t\t<fric_coeff>0</fric_coeff>\n"
                "\t\t\t<smooth_aug>1</smooth_aug>\n"
                f"\t\t\t<flip_primary>{flip}</flip_primary>\n\t\t\t<flip_secondary>{flip}</flip_secondary>\n"
                "\t\t\t<shell_bottom_primary>0</shell_bottom_primary>\n"
                "\t\t\t<shell_bottom_secondary>0</shell_bottom_secondary>\n"
                "\t\t\t<offset>0</offset>\n\t\t</contact>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
                '<face_data data="contact gap;contact pressure" delim="," surface="leaflet"/>',
                '<element_data data="Ex;Ey;Ez;Exy;Eyz;Exz;E1;E2;E3" delim="," elem_set="Leaflet"/>',
            ),
        ],
    )


def shell_self_contact(doc=None, extra=None):
    """Self-contact of one shell surface under the contact potential.

    One strip of quad4 shells folded into a U: two flat flaps 2 mm apart
    joined by a half cylinder. The lower flap's free edge is fixed and the
    upper flap's free edge is lowered by 1.8 mm in 30 steps, so the flaps come
    within the potential's range (0.5 mm) over the last five steps. The surface pair names the same surface as
    primary and secondary, as the leaflet contact in the mitral model does,
    with that model's potential parameters. The suite's one contact potential
    problem (co62) has two separate solid bodies.
    """
    n_flap, n_fold, width = 6, 6, 3
    length, gap = 6.0, 1.0  # flap length, half the distance between flaps
    arc = math.pi * gap
    total = 2 * length + arc

    def mapping(u, v):
        s = u * total
        if s <= length:  # upper flap, from its free edge towards the fold
            return (length - s, 3.0 * v, gap)
        if s <= length + arc:
            a = (s - length) / gap
            return (-gap * math.sin(a), 3.0 * v, gap * math.cos(a))
        return (s - length - arc, 3.0 * v, -gap)

    # Uneven spacing along the strip so each region has whole elements.
    nu = 2 * n_flap + n_fold
    breaks = (
        [length * i / n_flap for i in range(n_flap)]
        + [length + arc * i / n_fold for i in range(n_fold)]
        + [length + arc + length * i / n_flap for i in range(n_flap + 1)]
    )
    sheet = Sheet((nu, width), lambda u, v: mapping(breaks[round(u * nu)] / total, v))
    upper_edge = sheet.edge(lambda i, j: i == 0)
    lower_edge = sheet.edge(lambda i, j: i == nu)
    domain, data = sheet.domain_xml("Part1", "m")
    # `extra(sheet, n_flap, nu)` gives a variant its own mesh items, sections
    # after the contact and output records: (mesh, sections, output section).
    extra_mesh, extra_sections, out = extra(sheet, n_flap, nu) if extra else ((), (), None)
    return deck(
        doc or docstring(shell_self_contact),
        [
            control(
                steps=30,
                dt=1 / 30,
                extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n",
            ),
            section("Material", material_xml(1, "m", "lee_sacks")),
            section(
                "Mesh",
                sheet.mesh_xml("Part1"),
                nodeset("upper_edge", upper_edge),
                nodeset("lower_edge", lower_edge),
                surface("leaflet", list(sheet.elems.values())),
                '\t\t<SurfacePair name="self">\n\t\t\t<primary>leaflet</primary>\n'
                "\t\t\t<secondary>leaflet</secondary>\n\t\t</SurfacePair>",
                *extra_mesh,
            ),
            domain,
            data,
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="lower_edge" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="fixxy" node_set="upper_edge" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                '\t\t<bc name="close" node_set="upper_edge" type="prescribed displacement">\n'
                '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">-1.8</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Contact",
                '\t\t<contact name="self" surface_pair="self" type="contact potential">\n'
                "\t\t\t<kc>2</kc>\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.2</R_in>\n"
                "\t\t\t<R_out>0.5</R_out>\n\t\t\t<R0_min>0</R0_min>\n"
                "\t\t\t<w_tol>0.6</w_tol>\n\t\t</contact>",
            ),
            *extra_sections,
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            out
            or output(
                f'<node_data data="uz;Rz" delim=",">{",".join(map(str, upper_edge))}</node_data>',
                f'<node_data data="ux;uy;uz" delim=",">{sheet.nid(n_flap // 2, 1)},{sheet.nid(nu - n_flap // 2, 1)}</node_data>',
            ),
        ],
    )


def valve_outputs_fold():
    """The outputs the open mitral closure input asks for, on a small case.

    The folded strip of sh_self_contact_fold (one quad4 shell surface in
    contact with itself under the contact potential), with three springs
    between the flaps in two discrete sets, as the chords of the mitral
    model are attached to its leaflet. The Output section is that of
    P2Prolapse_Mitral.feb (FEBio model repository, project 134): the same
    eight plot variables, and log data written to files of their own:
    `element_data` of `Ux;Uy;Uz;s1;E1` for two element sets, `face_data` of
    `contact gap` and `surface_data` of `contact area`. Added to it: the plot
    variable `reaction forces` (which the TPVR input of the repository
    requests), `contact pressure` beside the gap, the spring forces, and a
    few records with the `format` attribute and with no file, which go to
    the log file itself.
    """

    def extra(sheet, n_flap, nu):
        nv = sheet.n[1]
        # Springs from the upper flap straight down to the lower flap: they
        # are compressed as the flaps close. One in the first set, two in the
        # second, so the order of the sets in the plot file can be seen.
        pairs = [(sheet.nid(i, j), sheet.nid(nu - i, j)) for i, j in ((2, 1), (3, 2), (4, 1))]

        def dset(name, rows):
            body = "\n".join(f"\t\t\t<delem>{a},{b}</delem>" for a, b in rows)
            return f'\t\t<DiscreteSet name="{name}">\n{body}\n\t\t</DiscreteSet>'

        def eset(name, ids):
            return f'\t\t<ElementSet name="{name}">{",".join(map(str, ids))}</ElementSet>'

        # Element sets, as the leaflet regions of the mitral model: the upper
        # flap and the lower flap (elements are numbered along the strip).
        upper = [e for e in sheet.elems if (e - 1) % nu < n_flap]
        lower = [e for e in sheet.elems if (e - 1) % nu >= nu - n_flap]
        mesh = [dset("chord_a", pairs[:1]), dset("chord_b", pairs[1:]), eset("upper", upper), eset("lower", lower)]
        discrete = section(
            "Discrete",
            '\t\t<discrete_material id="1" name="chord_a" type="linear spring">\n\t\t\t<E>0.02</E>\n'
            "\t\t</discrete_material>",
            '\t\t<discrete_material id="2" name="chord_b" type="linear spring">\n\t\t\t<E>0.01</E>\n'
            "\t\t</discrete_material>",
            '\t\t<discrete dmat="1" discrete_set="chord_a"/>',
            '\t\t<discrete dmat="2" discrete_set="chord_b"/>',
        )
        plot = (
            '\t\t<plotfile type="febio">\n'
            + "".join(
                f'\t\t\t<var type="{v}"/>\n'
                for v in (
                    "displacement", "stress", "relative volume", "contact gap", "discrete element force",
                    "shell thickness", "Lagrange strain", "contact pressure", "reaction forces",
                    "contact area", "right stretch", "nodal velocity", "discrete element stretch",
                    "discrete element elongation", "discrete element percent elongation",
                    "discrete element direction", "discrete element length", "discrete element signed force",
                )  # fmt: skip
            )
            + "\t\t</plotfile>"
        )
        records = [
            '<element_data data="Ux;Uy;Uz;s1;E1" file="vo_upper.csv" elem_set="upper"/>',
            '<element_data data="Ux;Uy;Uz;s1;E1" file="vo_lower.csv" elem_set="lower"/>',
            '<face_data data="contact gap" file = "vo_contact.csv" surface="leaflet"/>',
            '<surface_data data="contact area" file="vo_contactarea.csv" surface="leaflet"/>',
            # In the log file itself, where make_references.py reads them.
            '<element_data data="Ux;Uy;Uz;s1;E1" delim="," elem_set="upper"/>',
            '<element_data data="Ux;Uy;Uz;s1;E1" delim="," elem_set="lower"/>',
            '<face_data data="contact gap;contact pressure" delim="," surface="leaflet"/>',
            '<surface_data data="contact area" delim="," surface="leaflet"/>',
            '<element_data data="J;s1;s2;s3;E1;E2;E3;sx;sy;sz;sxy;syz;sxz;Ex;Ey;Ez;Exy;Eyz;Exz" delim=","/>',
            '<node_data data="ux;uy;uz;Rx;Ry;Rz" delim=","/>',
            '<element_data data="discrete element force" delim="," elem_set="chord_a"/>',
            '<element_data data="discrete element force" delim="," elem_set="chord_b"/>',
            '<element_data data="discrete element elongation;discrete element stretch" delim="," elem_set="chord_a"/>',
            '<element_data data="effective stress" delim=","/>',
            # The `format` attribute, to a file.
            f'<node_data data="ux;uy;uz" format="node %i: %g %g %g" file="vo_format.txt">{sheet.nid(0, 0)},{sheet.nid(0, nv)}</node_data>',
        ]
        log = "\t\t<logfile>\n" + "\n".join(f"\t\t\t{r}" for r in records) + "\n\t\t</logfile>"
        return mesh, [discrete], section("Output", plot, log)

    return shell_self_contact(inspect.cleandoc(valve_outputs_fold.__doc__), extra)


def ring_in_tube():
    """A ring crimped by a tube and released with a stiffer modulus.

    The reduced form of the device simulations in Zelonis et al.
    (arXiv 2507.06337): a quarter of a neo-Hookean ring (radii 9 and 10 mm)
    inside a tube (inner radius 10.6 mm), plane strain, hex8 elements,
    contact potential between them, non-matching meshes. The tube is driven
    radially (prescribed deformation, x = F X with F = diag(a, a, 1)): it
    contracts to 85 percent by t = 1, holds while the ring's Young's modulus
    is raised from 0.25 to 1 by a load curve (t = 1 to 1.5), then opens to
    95 percent by t = 2.5. Every tube node is prescribed, so the tube acts as
    a moving wall. The quantity of interest is the ring's hoop force, read as
    the reaction on its symmetry plane, before and after the modulus step.
    """
    quarter = math.pi / 2

    def polar(r, t, z):
        return (r * math.cos(t), r * math.sin(t), z)

    ring = Grid((1, 12, 1), (1.0, quarter, 1.0), origin=(9.0, 0.0, 0.0), mapping=polar)
    tube = Grid((1, 9, 1), (1.0, quarter, 1.0), origin=(10.6, 0.0, 0.0),
                first_node=len(ring.nodes) + 1, first_elem=len(ring.elems) + 1,
                mapping=polar)  # fmt: skip
    ring_mat = material_xml(1, "ring", "neo_hookean", {"E": "@"}).replace(
        "<E>@</E>", '<E lc="2">1</E>'
    )
    return deck(
        docstring(ring_in_tube),
        [
            control(
                steps=25,
                dt=0.1,
                extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n",
            ),
            section("Material", ring_mat, material_xml(2, "tube", "neo_hookean")),
            section(
                "Mesh",
                ring.nodes_xml("Ring"),
                tube.nodes_xml("Tube"),
                ring.elems_xml("PartRing"),
                tube.elems_xml("PartTube"),
                nodeset("ring_all", list(ring.nodes)),
                nodeset("ring_y0", ring.face_nodes(1, 0)),
                nodeset("ring_x0", ring.face_nodes(1, 1)),
                nodeset("tube_all", list(tube.nodes)),
                surface("ring_outer", ring.face_quads(0, 1)),
                surface("tube_inner", tube.face_quads(0, 0)),
                '\t\t<SurfacePair name="pair">\n\t\t\t<primary>ring_outer</primary>\n'
                "\t\t\t<secondary>tube_inner</secondary>\n\t\t</SurfacePair>",
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="PartRing" mat="ring"/>',
                '\t\t<SolidDomain name="PartTube" mat="tube"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="plane" node_set="ring_all" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                # Prescribed to zero, not fixed: FEBio logs no reaction for a
                # fixed degree of freedom, and the hoop force is read here.
                '\t\t<bc name="symy" node_set="ring_y0" type="prescribed displacement">\n'
                "\t\t\t<dof>y</dof>\n\t\t\t<value>0</value>\n"
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
                '\t\t<bc name="symx" node_set="ring_x0" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>0</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                '\t\t<bc name="crimp" node_set="tube_all" type="prescribed deformation">\n'
                '\t\t\t<scale lc="1">1</scale>\n'
                "\t\t\t<F>0,0,0,0,0,0,0,0,1</F>\n\t\t</bc>",
            ),
            section(
                "Contact",
                '\t\t<contact name="potential" surface_pair="pair" type="contact potential">\n'
                "\t\t\t<kc>1e-2</kc>\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.3</R_in>\n"
                "\t\t\t<R_out>0.5</R_out>\n\t\t\t<R0_min>0</R0_min>\n"
                "\t\t\t<w_tol>0</w_tol>\n\t\t</contact>",
            ),
            section(
                "LoadData",
                # Scale s gives x = X + s (F - I) X = (1 - s) X in the plane.
                load_curve(1, [(0, 0), (1, 0.15), (1.5, 0.15), (2.5, 0.05)]),
                load_curve(2, [(0, 0.25), (1, 0.25), (1.5, 1), (2.5, 1)]),
            ),
            output(
                f'<node_data data="ux;uy" delim=",">{ring.nid(1, 0, 0)}</node_data>',
                '<node_data data="Ry" delim="," node_set="ring_y0"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="PartRing"/>',
            ),
        ],
    )


# --------------------------------------------------------------------------
# Several analysis steps (docs/design/steps.md)
# --------------------------------------------------------------------------
def step_xml(sid, name, control_xml, *sections):
    """One <step> of a <Step> section: its Control and the sections whose
    features act only while the step runs."""
    body = "\n".join(s for s in (control_xml, *sections) if s)
    return f'\t\t<step id="{sid}" name="{name}">\n{body}\n\t\t</step>'


def two_step_shell_patch():
    """A Lee-Sacks shell patch in two steps: activation and release on shells.

    The 10 mm patch of `sh_lee_sacks_pressure` (6x6 quad4 shells, mass damping
    C = 3000). Three edges are pinned for the whole run. Step 1 is static: the
    pressure of 13.3 kPa is ramped on over five time steps while a condition
    declared in the step pins the fourth edge (x = 10) too. Step 2 is dynamic:
    the fourth edge is released, since its condition ended with step 1, and a
    nodal force declared in step 2 is ramped onto the center node. The
    pressure and the mass damping are declared at the top level and act in
    both steps; the damping has no effect in the static one. The dynamic step
    starts from rest, as FEBio starts a dynamic step that is not at time
    zero. The suite's two-step problems (ms01 to ms05) are solids and switch
    one feature each.
    """
    n = 6
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    three = sheet.edge(lambda i, j: i == 0 or j in (0, n))
    fourth = [sheet.nid(n, j) for j in range(1, n)]
    center = sheet.nid(n // 2, n // 2)
    domain, data = sheet.domain_xml("Part1", "m")
    pin = "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n"
    return deck(
        inspect.cleandoc(two_step_shell_patch.__doc__),
        [
            section("Material", material_xml(1, "m", "lee_sacks")),
            section(
                "Mesh",
                sheet.mesh_xml("Part1"),
                nodeset("three_edges", three),
                nodeset("fourth_edge", fourth),
                nodeset("center", [center]),
                surface("face", list(sheet.elems.values())),
            ),
            domain,
            data,
            section(
                "Boundary",
                f'\t\t<bc name="pin" node_set="three_edges" type="zero displacement">\n{pin}\t\t</bc>',
            ),
            section(
                "Loads",
                '\t\t<surface_load name="p" surface="face" type="pressure">\n'
                '\t\t\t<pressure lc="1">-13.3</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
                "\t\t</surface_load>",
                '\t\t<body_load elem_set="Part1" type="mass damping">\n'
                "\t\t\t<C>3000</C>\n\t\t</body_load>",
            ),
            section(
                "Step",
                step_xml(
                    1, "inflate", control("STATIC", steps=5, dt=1e-3),
                    section(
                        "Boundary",
                        f'\t\t<bc name="hold" node_set="fourth_edge" type="zero displacement">\n{pin}\t\t</bc>',
                    ),
                ),
                step_xml(
                    2, "release", _dynamic_control(steps=20, dt=2e-4),
                    section(
                        "Loads",
                        '\t\t<nodal_load name="poke" node_set="center" type="nodal_force">\n'
                        "\t\t\t<relative>0</relative>\n"
                        '\t\t\t<value lc="2">0,0,20</value>\n'
                        "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</nodal_load>",
                    ),
                ),
            ),  # fmt: skip
            section(
                "LoadData",
                load_curve(1, [(0, 0), (0.005, 1), (0.02, 1)]),
                load_curve(2, [(0.005, 0), (0.009, 1)]),
            ),
            output(
                f'<node_data data="ux;uy;uz" delim=",">{center},{fourth[len(fourth) // 2]}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def two_step_block_fix():
    """Conditions that overlap, and a fixed condition that starts in step 2.

    One neo-Hookean hex8 with symmetry planes. At the top level the z
    displacement of the top face is also named by a fixed condition. Step 1
    is static: a prescribed displacement declared in the step pulls the top
    face up by 0.2, which overrides the fixed condition on the same
    components (FEPrescribedNodeSet::Activate), and the free side faces draw
    in. Step 2 is dynamic. The prescribed condition ended with step 1 and
    left the top face open, although the top-level fixed condition still
    names it (FEPrescribedNodeSet::Deactivate), so the top face is free and
    the block rings. A fixed condition declared in step 2 takes the x
    displacement of the face x = 1, which had drawn in: FEBio returns it to
    zero in the first time step of step 2 (FEFixedBC::Activate) and does not
    hold it where it was. The dynamic step starts from rest. Logged at the
    node (1, 1, 1): x and z displacement and velocity. The velocity in x is
    that of a fixed component, which FEBio goes on updating.
    """
    grid = Grid((1, 1, 1), (1, 1, 1))
    sets, bcs = _block_bcs(grid)
    return deck(
        inspect.cleandoc(two_step_block_fix.__doc__),
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *sets,
                nodeset("top", grid.face_nodes(2, 1)),
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                *bcs,
                '\t\t<bc name="alsofixed" node_set="top" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Step",
                step_xml(
                    1, "pull", control("STATIC", steps=5, dt=0.2),
                    section(
                        "Boundary",
                        '\t\t<bc name="pull" node_set="top" type="prescribed displacement">\n'
                        '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">0.2</value>\n'
                        "\t\t\t<relative>0</relative>\n\t\t</bc>",
                    ),
                ),
                step_xml(
                    2, "ring", control("DYNAMIC", steps=20, dt=0.1),
                    section(
                        "Boundary",
                        '\t\t<bc name="clamp" node_set="x1" type="zero displacement">\n'
                        "\t\t\t<x_dof>1</x_dof><y_dof>0</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                    ),
                ),
            ),  # fmt: skip
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                f'<node_data data="ux;uz;vx;vz" delim=",">{grid.nid(1, 1, 1)}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def normal_displacement_tube():
    """`normal displacement` on a tube, in two steps, the second with `relative`.

    A short neo-Hookean tube (E = 1, v = 0.3) of 12 x 2 hex8, one through the
    wall, with an elliptic section: the outer surface has half axes 1.2 and
    1, the inner surface is the outer one scaled by 0.8, and the length is 1.
    The section is elliptic so that the nodal normals are not simply radial:
    FEBio sums, at every corner of every facet, the cross product of the two
    edges there, so a node's normal weights its facets by their size
    (FEPrescribedNormalDisplacement::Activate).

    Step 1 (static, to t = 1): a `normal displacement` on the outer surface,
    declared in the step, with scale -0.1 on a ramp. The facets have their
    normals outward, so the surface is pressed inward by 0.1. All three
    displacement components of the outer nodes are prescribed; the inner
    surface is free.

    Step 2 (static, to t = 2): the condition of step 1 has ended, and a
    second one on the same surface, with scale -0.05 on a ramp from 0 at
    t = 1 and `relative` 1, presses 0.05 further from where the nodes are.
    Without `relative` the surface would return to its reference position at
    the start of the step.
    """
    count, layers = 12, 2
    nodes, node_id = [], {}
    for k in range(layers + 1):
        for j in range(count):
            angle = 2.0 * math.pi * j / count
            for i, factor in enumerate((0.8, 1.0)):
                node_id[i, j, k] = len(nodes) + 1
                nodes.append((factor * 1.2 * math.cos(angle), factor * math.sin(angle), k / layers))
    node_rows = "\n".join(
        f'\t\t\t<node id="{n + 1}">{x:.12g},{y:.12g},{z:.12g}</node>' for n, (x, y, z) in enumerate(nodes)
    )
    elems, outer = [], []
    for k in range(layers):
        for j in range(count):
            jn = (j + 1) % count
            # r x theta = z: FEBio's hex8 order, bottom face then top face.
            elems.append(
                [node_id[0, j, k], node_id[1, j, k], node_id[1, jn, k], node_id[0, jn, k],
                 node_id[0, j, k + 1], node_id[1, j, k + 1], node_id[1, jn, k + 1], node_id[0, jn, k + 1]]
            )  # fmt: skip
            # theta x z = r: the normal of the outer facet points outward.
            outer.append([node_id[1, j, k], node_id[1, jn, k], node_id[1, jn, k + 1], node_id[1, j, k + 1]])
    elem_rows = "\n".join(
        f'\t\t\t<elem id="{e + 1}">{",".join(map(str, c))}</elem>' for e, c in enumerate(elems)
    )

    def press(name, scale, lc, relative):
        return (
            f'\t\t<bc name="{name}" surface="outer" type="normal displacement">\n'
            f'\t\t\t<scale lc="{lc}">{scale:g}</scale>\n'
            "\t\t\t<surface_hint>0</surface_hint>\n"
            f"\t\t\t<relative>{relative}</relative>\n\t\t</bc>"
        )

    return deck(
        inspect.cleandoc(normal_displacement_tube.__doc__),
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="hex8" name="Part1">\n{elem_rows}\n\t\t</Elements>',
                surface("outer", outer),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Step",
                step_xml(
                    1, "press", control("STATIC", steps=5, dt=0.2),
                    section("Boundary", press("press", -0.1, 1, 0)),
                ),
                step_xml(
                    2, "further", control("STATIC", steps=5, dt=0.2),
                    section("Boundary", press("further", -0.05, 2, 1)),
                ),
            ),  # fmt: skip
            section(
                "LoadData",
                load_curve(1, [(0, 0), (1, 1)]),
                load_curve(2, [(1, 0), (2, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<node_data data="Rx;Ry;Rz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def two_step_contact_potential():
    """A contact potential declared in the second step.

    The two blocks of `bk_contact_potential_patch`, with the same motion of
    the upper block, in two static steps. In step 1 (to t = 0.4) no interface
    is declared, and the upper block comes within R_out of the lower one with
    no force between them. Step 2 (to t = 1) declares the contact potential,
    which acts from its first time step on. The reaction on the driven face
    is zero through step 1 and jumps when the interface is activated.
    """
    text = contact_potential_patch(inspect.cleandoc(two_step_contact_potential.__doc__))
    head, rest = text.split("\t<Control>", 1)
    control_body, rest = rest.split("\t</Control>\n", 1)
    before, rest = rest.split("\t<Contact>\n", 1)
    contact_body, after = rest.split("\t</Contact>\n", 1)
    one = "\t<Control>" + control_body + "\t</Control>"
    steps = section(
        "Step",
        step_xml(1, "approach", one.replace("<time_steps>20<", "<time_steps>8<")),
        step_xml(
            2, "contact", one.replace("<time_steps>20<", "<time_steps>12<"),
            "\t<Contact>\n" + contact_body + "\t</Contact>",
        ),
    )  # fmt: skip
    load_data = after.index("\t<LoadData>")
    return head + before + after[:load_data] + steps + "\n" + after[load_data:]


def two_step_held_map():
    """A per-node displacement applied in step 1 and held through step 2.

    A 10 mm square patch of 6x6 quad4 Lee-Sacks shells raised into a dome
    1.5 mm high (a flat sheet would buckle when its boundary is drawn in),
    with mass damping C = 3000, in two dynamic steps with the solver settings
    of the mitral model. This is the pattern of a band annuloplasty: the
    boundary is reduced first and the leaflets are loaded after. The edge y = 0 (the
    "band") is pinned. Every other boundary node is moved by its own
    displacement from three scalar NodeData maps, toward the pinned edge by an
    amount that follows a sine along the boundary, with a small part out of
    the plane. The conditions are declared at the top level on a load curve
    that rises over step 1 and is constant after, so the boundary is held
    where step 1 left it: a condition declared in step 1 would be released
    when the step ends. The shell displacement (the back face, sx, sy, sz) is
    prescribed from the same maps, so the director of a moved node is kept as
    a clamped edge keeps it; left fixed at zero it would be sheared by the
    whole displacement. Step 2 declares the pressure of 13.3 kPa.
    """
    n = 6
    sheet = Sheet(
        (n, n),
        lambda u, v: (10 * u, 10 * v, 1.5 * math.sin(math.pi * u) * math.sin(math.pi * v)),
    )
    band = sheet.edge(lambda i, j: j == 0)
    moved = sheet.edge(lambda i, j: j > 0 and (i in (0, n) or j == n))
    center = sheet.nid(n // 2, n // 2)
    domain, data = sheet.domain_xml("Part1", "m")

    def move(x, y, _z):
        # In the plane toward the point (5, 0) of the pinned edge, by 0.08 of
        # the distance times the sine of the angle from that edge; out of the
        # plane a tenth of that.
        a, b = x - 5.0, y
        s = 0.08 * b / math.hypot(a, b)
        return (-s * a, -s * b, 0.1 * s * b)

    maps = []
    for k, axis in enumerate("xyz"):
        rows = "\n".join(
            f'\t\t\t<node lid="{i}">{move(*sheet.nodes[nid])[k]:.17g}</node>'
            for i, nid in enumerate(moved, start=1)
        )
        maps.append(
            f'\t\t<NodeData name="reduce_d{axis}" data_type="scalar" node_set="moved">\n'
            f"{rows}\n\t\t</NodeData>"
        )
    data = data.replace("\t</MeshData>", "\n".join(maps) + "\n\t</MeshData>")
    assert "reduce_dz" in data
    bcs = [
        '\t\t<bc name="band" node_set="band" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
        '\t\t<bc name="band_shell" node_set="band" type="zero shell displacement">\n'
        "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
    ]
    for kind, prefix in (("prescribed displacement", ""), ("prescribed shell displacement", "s")):
        bcs += [
            f'\t\t<bc name="reduce_{prefix}{axis}" node_set="moved" type="{kind}">\n'
            f"\t\t\t<dof>{prefix}{axis}</dof>\n"
            f'\t\t\t<value lc="1" type="map">reduce_d{axis}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
            for axis in "xyz"
        ]
    return deck(
        inspect.cleandoc(two_step_held_map.__doc__),
        [
            section("Material", material_xml(1, "m", "lee_sacks")),
            section(
                "Mesh",
                sheet.mesh_xml("Part1"),
                nodeset("band", band),
                nodeset("moved", moved),
                surface("face", list(sheet.elems.values())),
            ),
            domain,
            data,
            section("Boundary", *bcs),
            section(
                "Loads",
                '\t\t<body_load elem_set="Part1" type="mass damping">\n'
                "\t\t\t<C>3000</C>\n\t\t</body_load>",
            ),
            section(
                "Step",
                step_xml(1, "reduce", _dynamic_control(steps=10, dt=2e-4)),
                step_xml(
                    2, "pressurize", _dynamic_control(steps=20, dt=2e-4),
                    section(
                        "Loads",
                        '\t\t<surface_load name="p" surface="face" type="pressure">\n'
                        '\t\t\t<pressure lc="2">-13.3</pressure>\n'
                        "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                        "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
                        "\t\t</surface_load>",
                    ),
                ),
            ),  # fmt: skip
            section(
                "LoadData",
                load_curve(1, [(0, 0), (0.002, 1)]),
                load_curve(2, [(0.002, 0), (0.005, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def rigid_lid(joint=False, top=False, dynamic=False, release=False):
    """A rigid body that the input moves, on top of an elastic block.

    A skewed block of 2 x 2 x 3 hex8: the lower two layers are neo-Hookean,
    the top layer is a rigid body ("lid") that shares its lower nodes with
    them, and the bottom face is fixed. The lid has no center_of_mass, so
    FEBio computes it from the mesh. Every component of the lid is fixed or
    prescribed in every step, by conditions declared in the steps:

        step 1  x displacement 0.1 and rotation Rw 0.15, on a curve
        step 2  all rotations fixed (the body keeps its rotation), x fixed
                (kept), z displacement -0.05 relative to where it is
        step 3  rotation Ru 0.1 on a curve, Rv and Rw fixed. FEBio builds
                the rotation vector of such a step from the prescribed
                values alone, so the rotation about z of steps 1 and 2 is
                gone in the first time step of step 3
        step 4  all three rotations prescribed with `relative`: Ru and Rv
                by zero, which keeps them (FEBio's way to hold a rotation
                while another is prescribed), Rw by 0.1 on a curve

    With joint=True, one static step: a second rigid body ("base", one hex8
    of its own, fixed in all six components), the lid fixed in everything
    but Ru, and a rigid revolute joint about x between the two, at the
    center_of_mass the lid's material declares, with a prescribed rotation
    of 0.2 on a curve. FEBio enforces the angle by a penalty with
    augmentations; the lid (body_a) turns by minus the rotation.

    With top=True, conditions of the model beside conditions of two steps,
    for FEBio's order of activation: at the top level a rigid_fixed on all
    six components and an x displacement of 0.1 with `relative` on a curve
    that runs through both steps (its reference is taken once, at the start
    of the run, so the lid is at 0.05 and 0.1 at the step ends, not 0.05
    and 0.15). Step 1 prescribes Rw 0.15, which takes the component from
    the fixed condition; when step 1 ends the component is open, whatever
    the fixed condition of the model says, and step 2 fixes it again with
    a condition of its own, which keeps the rotation. Step 2 also moves z
    by -0.05 with `relative`.

    With dynamic=True, the first step of the default input alone as an
    implicit dynamic step of 10 time steps of 0.1: the elastic block has
    mass, the lid none of its own.

    Logged: the displacement of every node and the stress of the elastic
    elements.
    """
    grid = Grid((2, 2, 3), (1, 1, 1.5), mapping=lambda x, y, z: (x + 0.1 * z, y, z * (1 + 0.1 * x)))
    soft = {e: c for e, c in grid.elems.items() if e <= 8}
    lid = {e: c for e, c in grid.elems.items() if e > 8}

    def elems(name, items):
        rows = "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in items.items())
        return f'\t\t<Elements type="hex8" name="{name}">\n{rows}\n\t\t</Elements>'

    def fixed(name, flags, rb="lid"):
        rows = "".join(f"\n\t\t\t<{d}_dof>{int(d in flags)}</{d}_dof>" for d in ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw"))
        return f'\t\t<rigid_bc name="{name}" type="rigid_fixed">\n\t\t\t<rb>{rb}</rb>{rows}\n\t\t</rigid_bc>'

    def moved(name, kind, dof, value, lc, relative=0):
        return (
            f'\t\t<rigid_bc name="{name}" type="{kind}">\n\t\t\t<rb>lid</rb>\n\t\t\t<dof>{dof}</dof>\n'
            f'\t\t\t<value lc="{lc}">{value:g}</value>\n\t\t\t<relative>{relative}</relative>\n\t\t</rigid_bc>'
        )

    rigid_material = '\t\t<material id="2" name="lid" type="rigid body">\n\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>{}\n\t\t</material>'
    mesh = [grid.nodes_xml("Object1"), elems("Part1", soft), elems("Part2", lid)]
    domains = ['\t\t<SolidDomain name="Part1" mat="m"/>', '\t\t<SolidDomain name="Part2" mat="lid"/>']
    boundary = section(
        "Boundary",
        '\t\t<bc name="bottom" node_set="bottom" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
    )
    sets = [
        nodeset("bottom", grid.face_nodes(2, 0)),
        nodeset("block", list(grid.nodes)),
        f'\t\t<ElementSet name="soft">{",".join(map(str, soft))}</ElementSet>',
    ]
    out = output(
        '<node_data data="ux;uy;uz" delim="," node_set="block"/>',
        f'<element_data data="{S_VARS}" delim="," elem_set="soft"/>',
    )
    if dynamic:
        return deck(
            inspect.cleandoc(rigid_lid.__doc__),
            [
                section("Material", material_xml(1, "m", "neo_hookean"), rigid_material.format("")),
                section("Mesh", *mesh, *sets),
                section("MeshDomains", *domains),
                boundary,
                section(
                    "Rigid",
                    fixed("f1", ("Ry", "Rz", "Ru", "Rv")),
                    moved("x", "rigid_displacement", "x", 0.1, 1),
                    moved("twist", "rigid_rotation", "Rw", 0.15, 1),
                ),
                control("DYNAMIC", steps=10, dt=0.1),
                section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
                out,
            ],
        )
    if top:
        return deck(
            inspect.cleandoc(rigid_lid.__doc__),
            [
                section("Material", material_xml(1, "m", "neo_hookean"), rigid_material.format("")),
                section("Mesh", *mesh, *sets),
                section("MeshDomains", *domains),
                boundary,
                section(
                    "Rigid",
                    fixed("all", ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw")),
                    moved("x of the model", "rigid_displacement", "x", 0.1, 3, relative=1),
                ),
                section(
                    "Step",
                    step_xml(
                        1, "twist", control("STATIC", steps=5, dt=0.2),
                        section("Rigid", moved("twist", "rigid_rotation", "Rw", 0.15, 1)),
                    ),
                    step_xml(
                        2, "press", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("again", ("Rw",)),
                            moved("down", "rigid_displacement", "z", -0.05, 2, relative=1),
                        ),
                    ),
                ),  # fmt: skip
                section(
                    "LoadData",
                    load_curve(1, [(0, 0), (1, 1)]),
                    load_curve(2, [(1, 0), (2, 1)]),
                    load_curve(3, [(0, 0), (2, 1)]),
                ),
                out,
            ],
        )
    if release:
        # A release, as the last stage of a clip procedure makes one: the
        # lid is moved in x and turned about z in step 1, and in step 2
        # those two components are open, with a `rigid_force` and a
        # `rigid_moment` of load_type TARGET that go, over the step, from
        # the reaction the lid had when the step started to -0.01 and to
        # zero. In step 3 a `rigid_force` of load_type LOAD with `relative`
        # adds 0.005 to the reaction of the start of that step.
        def load(name, kind, dof, value, load_type, relative=0):
            return (
                f'\t\t<rigid_load name="{name}" type="{kind}">\n\t\t\t<rb>lid</rb>\n\t\t\t<dof>{dof}</dof>\n'
                f"\t\t\t<value>{value:g}</value>\n\t\t\t<load_type>{load_type}</load_type>\n"
                f"\t\t\t<relative>{relative}</relative>\n\t\t</rigid_load>"
            )

        return deck(
            "A rigid lid on an elastic block, moved and then released by loads of type TARGET.\n\n"
            "The mesh and step 1 are those of bk_rigid_lid_moved. In step 2 the translation in x\n"
            "and the rotation about z of the lid are open; a rigid_force and a rigid_moment of\n"
            "load_type TARGET go from the reaction force and torque of the lid at the start of the\n"
            "step to -0.01 and to 0. In step 3 a rigid_force of load_type LOAD with relative 1 adds\n"
            "0.005 to the reaction at the start of that step.",
            [
                section("Material", material_xml(1, "m", "neo_hookean"), rigid_material.format("")),
                section("Mesh", *mesh, *sets),
                section("MeshDomains", *domains),
                boundary,
                section(
                    "Step",
                    step_xml(
                        1, "move", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f1", ("Ry", "Rz", "Ru", "Rv")),
                            moved("x", "rigid_displacement", "x", 0.1, 1),
                            moved("twist", "rigid_rotation", "Rw", 0.15, 1),
                        ),
                    ),
                    step_xml(
                        2, "let go", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f2", ("Ry", "Rz", "Ru", "Rv")),
                            load("let go x", "rigid_force", "Rx", -0.01, "TARGET"),
                            load("let go w", "rigid_moment", "Rw", 0.0, "TARGET"),
                        ),
                    ),
                    step_xml(
                        3, "more", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f3", ("Ry", "Rz", "Ru", "Rv")),
                            load("more x", "rigid_force", "Rx", 0.005, "LOAD", relative=1),
                        ),
                    ),
                ),  # fmt: skip
                section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
                out,
            ],
        )
    if not joint:
        return deck(
            inspect.cleandoc(rigid_lid.__doc__),
            [
                section("Material", material_xml(1, "m", "neo_hookean"), rigid_material.format("")),
                section("Mesh", *mesh, *sets),
                section("MeshDomains", *domains),
                boundary,
                section(
                    "Step",
                    step_xml(
                        1, "move", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f1", ("Ry", "Rz", "Ru", "Rv")),
                            moved("x", "rigid_displacement", "x", 0.1, 1),
                            moved("twist", "rigid_rotation", "Rw", 0.15, 1),
                        ),
                    ),
                    step_xml(
                        2, "press", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f2", ("Rx", "Ry", "Ru", "Rv", "Rw")),
                            moved("down", "rigid_displacement", "z", -0.05, 2, relative=1),
                        ),
                    ),
                    step_xml(
                        3, "tilt", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f3", ("Rx", "Ry", "Rz", "Rv", "Rw")),
                            moved("tilt", "rigid_rotation", "Ru", 0.1, 3),
                        ),
                    ),
                    step_xml(
                        4, "keep and twist", control("STATIC", steps=5, dt=0.2),
                        section(
                            "Rigid",
                            fixed("f4", ("Rx", "Ry", "Rz")),
                            moved("keep u", "rigid_rotation", "Ru", 0.0, 4, relative=1),
                            moved("keep v", "rigid_rotation", "Rv", 0.0, 4, relative=1),
                            moved("twist again", "rigid_rotation", "Rw", 0.1, 4, relative=1),
                        ),
                    ),
                ),  # fmt: skip
                section(
                    "LoadData",
                    load_curve(1, [(0, 0), (1, 1)]),
                    load_curve(2, [(1, 0), (2, 1)]),
                    load_curve(3, [(2, 0), (3, 1)]),
                    load_curve(4, [(3, 0), (4, 1)]),
                ),
                out,
            ],
        )
    base = Grid((1, 1, 1), (0.5, 0.5, 0.5), origin=(3.0, 0.0, 0.0), first_node=101, first_elem=101)
    base_nodes = base.nodes_xml("Object2")
    joint_xml = (
        '\t\t<rigid_connector name="hinge" type="rigid revolute joint">\n'
        "\t\t\t<body_a>lid</body_a>\n\t\t\t<body_b>base</body_b>\n"
        "\t\t\t<laugon>1</laugon>\n\t\t\t<tolerance>0</tolerance>\n"
        "\t\t\t<gaptol>1e-8</gaptol>\n\t\t\t<angtol>1e-8</angtol>\n"
        "\t\t\t<force_penalty>10</force_penalty>\n\t\t\t<moment_penalty>10</moment_penalty>\n"
        "\t\t\t<joint_origin>0.6,0.5,1.3</joint_origin>\n"
        "\t\t\t<rotation_axis>1,0,0</rotation_axis>\n\t\t\t<transverse_axis>0,1,0</transverse_axis>\n"
        "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>50</maxaug>\n"
        "\t\t\t<prescribed_rotation>1</prescribed_rotation>\n"
        '\t\t\t<rotation lc="1">0.2</rotation>\n\t\t\t<moment>0</moment>\n'
        "\t\t\t<auto_penalty>1</auto_penalty>\n\t\t</rigid_connector>"
    )
    return deck(
        inspect.cleandoc(rigid_lid.__doc__),
        [
            section(
                "Material",
                material_xml(1, "m", "neo_hookean"),
                rigid_material.format("\n\t\t\t<center_of_mass>0.6,0.5,1.3</center_of_mass>"),
                rigid_material.format("").replace('id="2" name="lid"', 'id="3" name="base"'),
            ),
            section("Mesh", mesh[0], base_nodes, mesh[1], mesh[2], base.elems_xml("Part3"), *sets),
            section("MeshDomains", *domains, '\t\t<SolidDomain name="Part3" mat="base"/>'),
            boundary,
            section(
                "Rigid",
                fixed("lid fixed", ("Rx", "Ry", "Rz", "Rv", "Rw")),
                fixed("base fixed", ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw"), rb="base"),
                joint_xml,
            ),
            control("STATIC", steps=5, dt=0.2),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            out,
        ],
    )


def sticky_grasp(primary="tri3"):
    """A rigid arm that turns up into a shell patch and holds it by sticky contact.

    The grasp of a clip arm in small. A flat 10 mm patch of 8 x 8 quad4
    Lee-Sacks shells, pinned on its four edges. Below it a rigid plate (the
    arm), tilted 20 degrees down from a hinge line along x, whose rotation
    about that line is prescribed ("rigid_rotation" Ru about the
    center_of_mass the material declares; the other five components are
    fixed): up by 30 degrees over the first ten time steps, so that the
    upper face of the arm passes through the patch from the far end inward,
    then back down by 18 degrees over the next ten, which pulls the patch
    down with it. A "sticky" interface in its penalty form joins the upper
    face of the arm (primary) to the patch (secondary): a node of the arm
    that crosses the patch is attached to the point it meets and stays
    attached (max_traction 0, snap_tol 0). The penalty is on a load curve
    that is zero at time zero. gap_offset 0.2 moves each arm node along its
    nodal normal, which FEBio takes once, in the reference configuration:
    the arm turns by up to 30 degrees and the offset does not turn with it.

    primary="tri3": the arm is tet4 and its face tri3, as the clip of the
    open mitral input (FEBio model repository, project 134), and the patch
    surface has its normal up, so flip_secondary is 1 for an arm that comes
    from below. primary="quad4": the arm is hex8 and its face quad4, and the
    patch surface is written with its facets reversed, so flip_secondary is 0.

    FEBio's suite has three sticky inputs (co42, sh30, sh31); each needs a
    rigid body with free components. Logged: the displacement of the patch
    nodes and the stress of the patch elements.
    """
    n = 8
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    edge = sheet.edge(lambda i, j: i in (0, n) or j in (0, n))
    hinge = (5.0, 1.7, -0.5)
    tilt = math.radians(-20.0)

    def place(x, s, t):
        # Plate coordinates (x, distance from the hinge line, height above
        # it) turned about the hinge line by the tilt.
        c, si = math.cos(tilt), math.sin(tilt)
        return (x, hinge[1] + c * s - si * t, hinge[2] + si * s + c * t)

    first_node = (n + 1) ** 2 + 1
    first_elem = n * n + 1
    arm = Grid(
        (3, 4, 1), (3.7, 5.1, 0.5), origin=(3.13, 0.37, -0.2), first_node=first_node, first_elem=first_elem,
        mapping=place)  # fmt: skip
    top = arm.face_quads(2, 1)
    if primary == "tri3":
        # Six tet4 per hex8 around the diagonal 0-6; the upper face of each
        # hex8 is then the two triangles 4-5-6 and 4-6-7.
        tets = []
        for c in arm.elems.values():
            tets += [[c[a] for a in t] for t in
                     ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))]  # fmt: skip
        arm_elements = (
            '\t\t<Elements type="tet4" name="Arm">\n'
            + "\n".join(
                f'\t\t\t<elem id="{first_elem + i}">{",".join(map(str, c))}</elem>' for i, c in enumerate(tets)
            )
            + "\n\t\t</Elements>"
        )
        facets = [f for q in top for f in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    else:
        arm_elements = arm.elems_xml("Arm")
        facets = top
    arm_surface = (
        '\t\t<Surface name="arm">\n'
        + "\n".join(f'\t\t\t<{primary} id="{k}">{",".join(map(str, c))}</{primary}>' for k, c in enumerate(facets, 1))
        + "\n\t\t</Surface>"
    )
    flip = 1 if primary == "tri3" else 0
    patch = [q if flip else q[::-1] for q in sheet.elems.values()]
    nodes_xml, elements_xml = sheet.mesh_xml("Leaflet").split("\n\t\t<Elements", 1)
    t = ",".join([f"{THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Leaflet">\n'
        + "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in sheet.elems)
        + "\n\t\t</ElementData>"
    )
    return deck(
        inspect.cleandoc(sticky_grasp.__doc__),
        [
            control(steps=20, dt=0.1),
            section(
                "Material",
                material_xml(1, "m", "lee_sacks"),
                '\t\t<material id="2" name="arm" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n"
                f"\t\t\t<center_of_mass>{hinge[0]:g},{hinge[1]:g},{hinge[2]:g}</center_of_mass>\n\t\t</material>",
            ),
            section(
                "Mesh",
                nodes_xml,
                arm.nodes_xml("Object2"),
                "\t\t<Elements" + elements_xml,
                arm_elements,
                nodeset("edge", edge),
                nodeset("leaflet_nodes", list(sheet.nodes)),
                surface("leaflet", patch),
                arm_surface,
                '\t\t<SurfacePair name="grasp">\n\t\t\t<primary>arm</primary>\n'
                "\t\t\t<secondary>leaflet</secondary>\n\t\t</SurfacePair>",
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Leaflet" mat="m" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n"
                "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
                '\t\t<SolidDomain name="Arm" mat="arm"/>',
            ),
            section("MeshData", thickness),
            section(
                "Boundary",
                '\t\t<bc name="pin" node_set="edge" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Rigid",
                '\t\t<rigid_bc name="hold" type="rigid_fixed">\n\t\t\t<rb>arm</rb>\n'
                + "".join(f"\t\t\t<R{c}_dof>{int(c != 'u')}</R{c}_dof>\n" for c in "xyzuvw")
                + "\t\t</rigid_bc>",
                '\t\t<rigid_bc name="turn" type="rigid_rotation">\n\t\t\t<rb>arm</rb>\n\t\t\t<dof>Ru</dof>\n'
                '\t\t\t<value lc="1">1</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>',
            ),
            section(
                "Contact",
                '\t\t<contact name="grasp" surface_pair="grasp" type="sticky">\n'
                "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0.01</tolerance>\n"
                '\t\t\t<penalty lc="2">100</penalty>\n'
                "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
                "\t\t\t<search_tolerance>0.02</search_tolerance>\n"
                "\t\t\t<max_traction>0</max_traction>\n\t\t\t<snap_tol>0</snap_tol>\n"
                f"\t\t\t<flip_secondary>{flip}</flip_secondary>\n"
                "\t\t\t<gap_offset>0.2</gap_offset>\n\t\t</contact>",
            ),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (1, math.radians(30.0)), (2, math.radians(12.0))]),
                load_curve(2, [(0, 0), (0.1, 1), (2, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim="," node_set="leaflet_nodes"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="Leaflet"/>',
            ),
        ],
    )


def sticky_grasp_in_step():
    """A sticky interface declared in the second step, after the arm has passed through the patch.

    The arm and the patch of `st_grasp_tri3`, with the same rotation of the
    arm, in two static steps. In step 1 (to t = 1) no interface is declared
    and the arm turns up through the patch, which does not move. Step 2 (to
    t = 2) declares the sticky interface, with a penalty that its load curve
    raises from zero at t = 1. FEBio's projection has no search radius, so
    in the first update of step 2 every arm node that is beyond the patch
    attaches to it at once, up to 0.9 away, and the patch is drawn to the
    arm as the penalty rises and the arm turns back down.
    """
    text = sticky_grasp().replace(inspect.cleandoc(sticky_grasp.__doc__), inspect.cleandoc(sticky_grasp_in_step.__doc__))
    text = text.replace("<pt>0,0</pt>\n\t\t\t\t<pt>0.1,1</pt>", "<pt>1,0</pt>\n\t\t\t\t<pt>1.5,1</pt>")
    assert "<pt>1.5,1</pt>" in text
    head, rest = text.split("\t<Control>", 1)
    control_body, rest = rest.split("\t</Control>\n", 1)
    before, rest = rest.split("\t<Contact>\n", 1)
    contact_body, after = rest.split("\t</Contact>\n", 1)
    one = ("\t<Control>" + control_body + "\t</Control>").replace("<time_steps>20<", "<time_steps>10<")
    steps = section(
        "Step",
        step_xml(1, "pass", one),
        step_xml(2, "grasp", one, "\t<Contact>\n" + contact_body + "\t</Contact>"),
    )
    load_data = after.index("\t<LoadData>")
    return head + before + after[:load_data] + steps + "\n" + after[load_data:]


RELEASE = (0.2, 0.004)  # max_traction and snap_tol of `st_block_released`
STICKY_RELEASE = """

Here with release: max_traction {tmax} and snap_tol {snap}. A node attaches
when it is within snap_tol of the slab, before it reaches it, and on the way
back each node is released when the traction along the slab's normal exceeds
max_traction, so the block comes off the slab node by node.
"""


def sticky_block_on_slab(max_traction=0.0, snap_tol=0.0):
    """An elastic block pushed into an elastic slab and pulled back, held by sticky contact.

    Both surfaces of the sticky interface are on deformable solids here, so
    the forces on the primary nodes act (in the `st_grasp` cases the primary
    is rigid and they do not) and the secondary is a face of solid elements,
    not a shell. A neo-Hookean slab of 4 x 4 x 1 hex8 with its upper face
    fixed; below it a neo-Hookean block of 2 x 2 x 2 hex8 whose upper face
    is tilted, so that its nodes reach the slab one row after another. The
    lower face of the block is moved up by 0.6 over ten time steps and back
    down, to 0.3 below where it started, over the next ten. The upper face of the block is the
    primary (quad4), the lower face of the slab the secondary (quad4,
    outward normals, flip_secondary 0); gap_offset 0.05; the penalty is on a
    load curve that is zero at time zero. On the way back the block is
    stretched by the nodes that hold.

    Logged: the displacement of every node and the stress of every element.
    """
    slab = Grid((4, 4, 1), (4.0, 4.0, 0.5))
    block = Grid(
        (2, 2, 2), (1.6, 1.7, 1.0), origin=(1.13, 1.21, -1.2), first_node=51, first_elem=17,
        mapping=lambda x, y, z: (x, y, z + 0.1 * (x - 1.13) * (z + 1.2)))  # fmt: skip
    pair = (
        '\t\t<SurfacePair name="hold">\n\t\t\t<primary>block_top</primary>\n'
        "\t\t\t<secondary>slab_bottom</secondary>\n\t\t</SurfacePair>"
    )
    bc = lambda name, nodes: (  # noqa: E731
        f'\t\t<bc name="{name}" node_set="{nodes}" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>{}</z_dof>\n\t\t</bc>"
    )
    doc = inspect.cleandoc(sticky_block_on_slab.__doc__)
    if max_traction:
        doc = doc.replace("\n\nLogged:", STICKY_RELEASE.rstrip().format(tmax=max_traction, snap=snap_tol) + "\n\nLogged:")
    return deck(
        doc,
        [
            control(steps=20, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                slab.nodes_xml("Object1"),
                block.nodes_xml("Object2"),
                slab.elems_xml("Slab"),
                block.elems_xml("Block"),
                nodeset("slab_top", slab.face_nodes(2, 1)),
                nodeset("block_bottom", block.face_nodes(2, 0)),
                surface("block_top", block.face_quads(2, 1)),
                surface("slab_bottom", slab.face_quads(2, 0)),
                pair,
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Slab" mat="m"/>',
                '\t\t<SolidDomain name="Block" mat="m"/>',
            ),
            section(
                "Boundary",
                bc("hold_slab", "slab_top").format(1),
                bc("guide_block", "block_bottom").format(0),
                '\t\t<bc name="move_block" node_set="block_bottom" type="prescribed displacement">\n'
                '\t\t\t<dof>z</dof>\n\t\t\t<value lc="1">1</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>',
            ),
            section(
                "Contact",
                '\t\t<contact name="hold" surface_pair="hold" type="sticky">\n'
                "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0.01</tolerance>\n"
                '\t\t\t<penalty lc="2">20</penalty>\n'
                "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
                "\t\t\t<search_tolerance>0.02</search_tolerance>\n"
                f"\t\t\t<max_traction>{max_traction:g}</max_traction>\n\t\t\t<snap_tol>{snap_tol:g}</snap_tol>\n"
                "\t\t\t<flip_secondary>0</flip_secondary>\n"
                "\t\t\t<gap_offset>0.05</gap_offset>\n\t\t</contact>",
            ),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (1, 0.6), (2, -0.3)]),
                load_curve(2, [(0, 0), (0.1, 1), (2, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


REATTACH = (0.2, 0.02)  # max_traction and snap_tol of `st_block_reattached`


def sticky_block_reattached():
    """The block of `st_block_released`, taken off the slab and pushed back on.

    Thirty time steps: the lower face of the block goes up by 0.6, down to
    0.4 below where it started, which releases every node (max_traction
    {tmax}), and up again by 0.5, where the nodes attach a second time, each
    to the point it now meets. snap_tol is {snap}, larger than max_traction
    over the penalty (0.01): a node that has just been released with a
    normal gap between the two is within snap_tol and attaches again in the
    next update, to its projection, which keeps the normal part of its gap
    and drops the part along the slab.

    Logged: the displacement of every node and the stress of every element.
    """
    text = sticky_block_on_slab(max_traction=REATTACH[0], snap_tol=REATTACH[1])
    doc = inspect.cleandoc(sticky_block_reattached.__doc__).format(tmax=REATTACH[0], snap=REATTACH[1])
    text = deck(doc, []).split("-->", 1)[0] + "-->" + text.split("-->", 1)[1]
    for old, new in (
        ("<time_steps>20<", "<time_steps>30<"),
        ("<pt>2,-0.3</pt>", "<pt>2,-0.4</pt>\n\t\t\t\t<pt>3,0.5</pt>"),
        ("<pt>2,1</pt>", "<pt>3,1</pt>"),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


SNAP_IN_STEP = 0.03  # snap_tol of `st_block_snap_in_step`


def sticky_block_snap_in_step():
    """A sticky interface declared in the second step, with nodes within snap_tol when the step starts.

    The block and the slab of `st_block_on_slab` in two static steps of ten
    time steps. Step 1 declares no interface and moves the lower face of the
    block down by 0.03, which leaves the highest row of its upper face 0.02
    short of the slab (with gap_offset 0.05). Step 2 declares the sticky
    interface with snap_tol {snap} and a constant penalty, and moves the
    block down to 0.3 below where it started. FEBio activates the interface
    when step 2 starts (a projection without snap_tol: nothing is behind the
    slab) and updates it before the first residual of the step's first time
    step, with snap_tol, at the positions of the end of step 1: the highest
    row attaches there and is held as the block moves away. Tested first
    after the first increment, those nodes would be beyond snap_tol and
    nothing would attach.

    Logged: the displacement of every node and the stress of every element.
    """
    text = sticky_block_on_slab(snap_tol=SNAP_IN_STEP)
    doc = inspect.cleandoc(sticky_block_snap_in_step.__doc__).format(snap=SNAP_IN_STEP)
    text = deck(doc, []).split("-->", 1)[0] + "-->" + text.split("-->", 1)[1]
    for old, new in (
        ("<pt>1,0.6</pt>", "<pt>1,-0.03</pt>"),
        ("<pt>0,0</pt>\n\t\t\t\t<pt>0.1,1</pt>", "<pt>0,1</pt>\n\t\t\t\t<pt>1,1</pt>"),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    head, rest = text.split("\t<Control>", 1)
    control_body, rest = rest.split("\t</Control>\n", 1)
    before, rest = rest.split("\t<Contact>\n", 1)
    contact_body, after = rest.split("\t</Contact>\n", 1)
    one = ("\t<Control>" + control_body + "\t</Control>").replace("<time_steps>20<", "<time_steps>10<")
    steps = section(
        "Step",
        step_xml(1, "approach", one),
        step_xml(2, "hold", one, "\t<Contact>\n" + contact_body + "\t</Contact>"),
    )
    load_data = after.index("\t<LoadData>")
    return head + before + after[:load_data] + steps + "\n" + after[load_data:]


def rigid_tied_nodes():
    """Nodes of an elastic block tied to a rigid body that the input moves.

    The boundary condition "rigid" (FERigidNodeSet) makes the nodes of a
    node set nodes of a rigid body. A skewed neo-Hookean block of 2 x 2 x 2
    hex8 with its bottom face fixed; beside it, sharing no node with it, a
    rigid body of one hex8 ("lid") with no center_of_mass, so FEBio computes
    it from the body's own element. The nine nodes of the block's upper face
    are tied to the lid, which is fixed in Ry, Rz, Ru and Rv and moved in x
    (0.1) and about z (Rw 0.15) on a curve over five time steps: the tied
    nodes turn about the lid's center, which is not above the block, and
    the block follows.

    Logged: the displacement of every node and the stress of the block.
    """
    grid = Grid((2, 2, 2), (1, 1, 1), mapping=lambda x, y, z: (x + 0.1 * z, y, z * (1 + 0.1 * x)))
    # Node ids run on from the block's: FEBio's log writes zeros for a node
    # of a node set whose id is not its position in the mesh plus one.
    lid = Grid((1, 1, 1), (0.5, 0.5, 0.5), origin=(1.6, 0.2, 1.3), first_node=28, first_elem=9)
    dofs = "".join(
        f"\n\t\t\t<{d}_dof>{int(d in ('Ry', 'Rz', 'Ru', 'Rv'))}</{d}_dof>" for d in ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw")
    )
    moved = lambda name, kind, dof, value: (  # noqa: E731
        f'\t\t<rigid_bc name="{name}" type="{kind}">\n\t\t\t<rb>lid</rb>\n\t\t\t<dof>{dof}</dof>\n'
        f'\t\t\t<value lc="1">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>'
    )
    return deck(
        inspect.cleandoc(rigid_tied_nodes.__doc__),
        [
            section(
                "Material",
                material_xml(1, "m", "neo_hookean"),
                '\t\t<material id="2" name="lid" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>",
            ),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                lid.nodes_xml("Object2"),
                grid.elems_xml("Part1"),
                lid.elems_xml("Part2"),
                nodeset("bottom", grid.face_nodes(2, 0)),
                nodeset("top", grid.face_nodes(2, 1)),
                nodeset("all", list(grid.nodes) + list(lid.nodes)),
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Part1" mat="m"/>',
                '\t\t<SolidDomain name="Part2" mat="lid"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="bottom" node_set="bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="tie" node_set="top" type="rigid">\n\t\t\t<rb>lid</rb>\n\t\t</bc>',
            ),
            section(
                "Rigid",
                f'\t\t<rigid_bc name="f1" type="rigid_fixed">\n\t\t\t<rb>lid</rb>{dofs}\n\t\t</rigid_bc>',
                moved("x", "rigid_displacement", "x", 0.1),
                moved("twist", "rigid_rotation", "Rw", 0.15),
            ),
            control("STATIC", steps=5, dt=0.2),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim="," node_set="all"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="Part1"/>',
            ),
        ],
    )


def rigid_spin(from_zero=False):
    """A rigid body alone, spun up by moments: the dynamics of a body.

    One skewed hex8 of material "rigid body" (density 2), so that its
    inertia is not diagonal, free in all six components, in a dynamic
    step of ten time steps of 0.1. Two `rigid_moment` loads, 0.4 about x
    and 0.25 about z, and a `rigid_force` of 0.3 in y, load_type LOAD. The
    body turns about an axis that is not a principal axis, so the angular
    momentum and the rotational mass matrix of FEBio's rigid solver are
    exercised, and it translates under the force.

    Two forms. Ramped: the loads follow a curve from 0 to 1, the stiffness
    is symmetric (FEBio then keeps the upper triangle of the rotational
    mass block, which is not symmetric) and reformed in every iteration.
    From zero: the loads act from time zero, so FEBio's initial
    accelerations are not zero; the stiffness is non-symmetric, with BFGS
    updates between reformations.

    Logged: the displacement of the eight nodes.
    """
    grid = Grid(
        (1, 1, 1), (1, 1, 1), mapping=lambda x, y, z: (x + 0.3 * y * z, y + 0.2 * x * z - 0.1 * x, z * (1 + 0.4 * x * y))
    )
    lc = "" if from_zero else ' lc="1"'
    load = lambda name, kind, dof, value: (  # noqa: E731
        f'\t\t<rigid_load name="{name}" type="{kind}">\n\t\t\t<rb>body</rb>\n\t\t\t<dof>{dof}</dof>\n'
        f"\t\t\t<value{lc}>{value:g}</value>\n\t\t\t<load_type>LOAD</load_type>\n"
        "\t\t\t<relative>0</relative>\n\t\t</rigid_load>"
    )
    step = control("DYNAMIC", steps=10, dt=0.1)
    if from_zero:
        step = step.replace(">symmetric<", ">non-symmetric<").replace("<max_ups>0<", "<max_ups>10<")
    return deck(
        inspect.cleandoc(rigid_spin.__doc__),
        [
            section(
                "Material",
                '\t\t<material id="1" name="body" type="rigid body">\n'
                "\t\t\t<density>2</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>",
            ),
            section("Mesh", grid.nodes_xml("Object1"), grid.elems_xml("Part1"), nodeset("all", list(grid.nodes))),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="body"/>'),
            section(
                "Rigid",
                load("about x", "rigid_moment", "Ru", 0.4),
                load("about z", "rigid_moment", "Rw", 0.25),
                load("along y", "rigid_force", "Ry", 0.3),
            ),
            step,
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim="," node_set="all"/>'),
        ],
    )


def sticky_grasp_free_arm():
    """`st_grasp_tri3` with its arm free to turn: sticky contact on a rigid
    body with unknowns.

    The prescribed rotation of the arm is taken out, so its rotation about
    x is open, and a `rigid_moment` of 400 about x on the same curve turns
    it into the patch. The step is dynamic: before a node attaches nothing
    but its inertia resists the arm. Twelve time steps pass before the arm
    reaches the patch; then 16 of its nodes attach and the patch is carried
    along. The stiffness of the interface acts on nodes of the arm, which
    have no unknowns of their own, so it has to reach the unknowns of the
    body.
    """
    text = _without_rigid_bc(sticky_grasp(), "turn")
    load = (
        '\t\t<rigid_load name="press" type="rigid_moment">\n\t\t\t<rb>arm</rb>\n\t\t\t<dof>Ru</dof>\n'
        '\t\t\t<value lc="1">400</value>\n\t\t\t<load_type>LOAD</load_type>\n'
        "\t\t\t<relative>0</relative>\n\t\t</rigid_load>\n"
    )
    for old, new in (("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>"), ("\t</Rigid>", load + "\t</Rigid>")):
        if text.count(old) != 1:
            raise ValueError(f"expected one {old!r}")
        text = text.replace(old, new)
    return text


def _without_rigid_bc(text: str, name: str) -> str:
    """An input without its first rigid condition of the given name."""
    changed, count = re.subn(
        rf'[ \t]*<rigid_bc name="{re.escape(name)}".*?</rigid_bc>\n', "", text, count=1, flags=re.DOTALL
    )
    if count != 1:
        raise ValueError(f"no rigid_bc named {name!r}")
    return changed


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {}
    for mat, path in MATERIAL_POINT_CASES:
        cases[f"mp_{mat}_{path}"] = (material_point(mat, path), 0, [MATERIALS[mat][0]])
    cases["ch_chord_slack_tension"] = (chord(), 1, ["nonlinear spring"])
    cases["ch_truss_chords"] = (truss_chords(), 2, ["linear truss", "linear-truss", "nodal_load"])
    cases["ch_spring_chords"] = (
        spring_chords(), 2,
        ["linear spring", "tension-only linear spring", "nonlinear spring"])  # fmt: skip
    cases["bk_hgo_three_field"] = (
        hgo_three_field_block(), 2, ["Holzapfel-Gasser-Ogden", "three-field-solid"])  # fmt: skip
    cases["bk_hgo_element_axes"] = (
        hgo_element_axes_block(), 2, ["HGO unconstrained", "ElementData mat_axis"])  # fmt: skip
    cases["bk_mass_damping"] = (damped_block(), 2, ["mass damping", "dynamic"])
    cases["bk_body_force"] = (body_force_block(), 2, ["const", "body force"])
    cases["bk_mass_damping_ramped"] = (
        damped_block_ramped(), 2, ["mass damping", "dynamic", "parameter load curve"])  # fmt: skip
    cases["bk_element_set_loads"] = (
        element_set_loads(), 2, ["mass damping", "const", "element set", "dynamic"])  # fmt: skip
    cases["bk_tet4_mass_damping"] = (
        tet4_damped_block(), 2, ["tet4", "mass damping", "const", "nodal_load", "dynamic"])  # fmt: skip
    cases["bk_surface_reaction_force"] = (
        surface_reaction_block(), 2, ["surface reaction force", "plot variables", "const", "nodal_load"])  # fmt: skip
    cases["bm_cantilever_3d"] = (
        beam_cantilever_3d(), 2, ["linear-beam", "line2", "line3", "zero rotation", "nodal_load", "plot variables"])  # fmt: skip
    cases["bm_cantilever_curves"] = (
        beam_cantilever_curves(), 2, ["linear-beam", "parameter load curve", "line2", "line3"])  # fmt: skip
    cases["bm_cantilever_curves_dynamic"] = (
        beam_cantilever_curves(True), 2, ["linear-beam", "parameter load curve", "dynamic"])  # fmt: skip
    cases["bm_body_force"] = (beam_body_force(), 2, ["linear-beam", "const", "body force"])
    cases["bm_static_after_dynamic"] = (
        beam_static_after_dynamic(), 2, ["linear-beam", "dynamic", "static after dynamic", "steps"])  # fmt: skip
    cases["bm_spun_arm"] = (
        beam_spun_arm(), 2, ["linear-beam", "dynamic", "prescribed rotation", "load controller math"])  # fmt: skip
    cases["bk_edge_on_plate"] = (
        edge_on_plate(), 2, ["edge-to-surface contact potential", "Edge"])  # fmt: skip
    cases["bk_edge_on_plate_r0_min"] = (
        edge_on_plate(r0_min=0.65), 2, ["edge-to-surface contact potential", "Edge", "R0_min"])  # fmt: skip
    cases["bk_penta6_block"] = (penta6_block(), 2, ["penta6", "const", "nodal_load"])
    cases["bk_penta6_dynamic"] = (
        penta6_block(dynamic=True), 2, ["penta6", "mass damping", "const", "nodal_load", "dynamic"])  # fmt: skip
    cases["sh_tri3_patch"] = (tri3_shell_patch(), 2, ["tri3", "elastic-shell", "const", "nodal_load"])
    cases["sh_tri3_pressure"] = (tri3_shell_pressure(), 2, ["tri3", "elastic-shell", "pressure"])
    cases["sh_tri3_pressure_bottom"] = (
        tri3_shell_pressure(bottom=True), 2, ["tri3", "elastic-shell", "pressure", "shell_bottom"])  # fmt: skip
    cases["sh_mixed_pressure"] = (
        tri3_shell_pressure(mixed=True), 2, ["tri3", "quad4", "elastic-shell", "pressure"])  # fmt: skip
    cases["bk_tet4_pressure"] = (tet4_pressure_block(), 2, ["tet4", "pressure"])
    cases["sh_tri3_dynamic"] = (
        tri3_shell_patch(dynamic=True), 2, ["tri3", "elastic-shell", "mass damping", "const", "dynamic"])  # fmt: skip
    cases["bk_three_field_penalty"] = (
        three_field_penalty_block(), 2, ["Holzapfel-Gasser-Ogden", "three-field-solid"])  # fmt: skip
    cases["bk_three_field_wedges"] = (
        three_field_wedges(), 2, ["Holzapfel-Gasser-Ogden", "three-field-solid", "penta6"])  # fmt: skip
    cases["lc_extend_modes"] = (load_curve_extend_modes(), 1, ["load curve", "extend"])
    cases["bk_modulus_load_curve"] = (
        modulus_step_block(), 2, ["material load curve"])  # fmt: skip
    cases["bk_contact_potential_patch"] = (
        contact_potential_patch(), 2, ["contact potential"])  # fmt: skip

    cases["bk_contact_potential_r0_min"] = (
        contact_potential_r0_min(), 2, ["contact potential", "R0_min"])  # fmt: skip
    cases["bk_contact_potential_higher_order"] = (
        contact_potential_higher_order(), 2, ["contact potential", "integration_rule", "contact gap"])  # fmt: skip
    cases["bk_contact_potential_higher_order_tri3"] = (
        contact_potential_higher_order("tri3"), 2, ["contact potential", "integration_rule", "contact gap", "tri3"])  # fmt: skip
    cases["bk_contact_potential_w_tol"] = (
        contact_potential_w_tol(), 2, ["contact potential", "w_tol"])  # fmt: skip
    cases["bk_contact_potential_ramped_kc"] = (
        contact_potential_ramped_kc(), 2, ["contact potential", "parameter load curve"])  # fmt: skip
    cases["sh_lee_sacks_pressure"] = (
        lee_sacks_shell_patch(), 2, ["isotropic Lee-Sacks", "elastic-shell", "pressure", "mass damping"])  # fmt: skip
    cases["sh_annulus_map"] = (
        shell_annulus_map(), 2, ["prescribed displacement", "NodeData", "elastic-shell"])  # fmt: skip
    cases["sl_fixed_curve"] = (
        slide_line_fixed_curve(), 2, ["slide-line", "Edge", "elastic-shell"])  # fmt: skip
    cases["sl_smooth_step"] = (
        slide_line_smooth_step(), 2, ["slide-line", "load curve SMOOTH STEP"])  # fmt: skip
    cases["sl_moving_curve"] = (
        slide_line_moving_curve(), 2, ["slide-line", "Edge", "elastic-shell"])  # fmt: skip
    cases["se_patch_to_target"] = (
        shell_patch_to_rigid_target(), 2, ["sliding-elastic", "tension", "rigid body", "elastic-shell"])  # fmt: skip
    # The same with both surfaces flipped, as the public FINESSE inputs have them.
    cases["se_patch_to_target_flipped"] = (
        shell_patch_to_rigid_target(flip=1), 2, ["sliding-elastic", "tension", "flip_primary", "flip_secondary"])  # fmt: skip
    cases["se_patch_to_quad_target"] = (
        shell_patch_to_rigid_target(facets="quad4"), 2, ["sliding-elastic", "tension", "quad4 target"])  # fmt: skip
    cases["sh_self_contact_fold"] = (
        shell_self_contact(), 2, ["contact potential", "self-contact", "elastic-shell"])  # fmt: skip
    cases["sh_self_contact_fold_r0_min"] = (
        shell_self_contact_r0_min(), 2, ["contact potential", "self-contact", "elastic-shell", "R0_min", "w_tol"])  # fmt: skip
    cases["vo_fold_with_chords"] = (
        valve_outputs_fold(), 2, ["contact potential", "self-contact", "discrete", "plot variables", "logfile"])  # fmt: skip
    cases["bk_ring_in_tube"] = (
        ring_in_tube(), 3, ["contact potential", "material load curve", "prescribed deformation"])  # fmt: skip
    cases["sh_two_step_pressure"] = (
        two_step_shell_patch(), 2, ["several steps", "elastic-shell", "pressure", "nodal_force", "release"])  # fmt: skip
    cases["bk_two_step_fix"] = (
        two_step_block_fix(), 2, ["several steps", "zero displacement", "prescribed displacement", "overlap"])  # fmt: skip
    cases["bk_normal_displacement_tube"] = (
        normal_displacement_tube(), 2, ["normal displacement", "relative", "several steps"])  # fmt: skip
    cases["bk_two_step_contact"] = (
        two_step_contact_potential(), 2, ["several steps", "contact potential"])  # fmt: skip
    cases["sh_two_step_held_map"] = (
        two_step_held_map(), 2, ["several steps", "prescribed displacement", "prescribed shell displacement", "NodeData"])  # fmt: skip
    cases["bk_rigid_lid_moved"] = (
        rigid_lid(), 2, ["rigid body", "rigid_displacement", "rigid_rotation", "several steps"])  # fmt: skip
    cases["bk_rigid_lid_joint"] = (
        rigid_lid(joint=True), 2, ["rigid body", "rigid revolute joint", "prescribed rotation"])  # fmt: skip
    cases["bk_rigid_lid_top_level"] = (
        rigid_lid(top=True), 2, ["rigid body", "rigid_displacement", "rigid_rotation", "relative", "several steps"])  # fmt: skip
    cases["bk_rigid_lid_dynamic"] = (
        rigid_lid(dynamic=True), 2, ["rigid body", "rigid_displacement", "rigid_rotation", "DYNAMIC"])  # fmt: skip
    cases["st_grasp_tri3"] = (
        sticky_grasp(), 2, ["sticky", "rigid body", "rigid_rotation", "gap_offset", "flip_secondary"])  # fmt: skip
    cases["st_grasp_quad4"] = (
        sticky_grasp(primary="quad4"), 2, ["sticky", "rigid body", "rigid_rotation", "gap_offset"])  # fmt: skip
    cases["st_grasp_in_step"] = (
        sticky_grasp_in_step(), 2, ["sticky", "several steps", "rigid body", "gap_offset", "flip_secondary"])  # fmt: skip
    cases["st_block_on_slab"] = (
        sticky_block_on_slab(), 2, ["sticky", "deformable primary", "solid secondary", "gap_offset"])  # fmt: skip
    cases["st_block_released"] = (
        sticky_block_on_slab(max_traction=RELEASE[0], snap_tol=RELEASE[1]), 2,
        ["sticky", "max_traction", "snap_tol", "deformable primary", "solid secondary"])  # fmt: skip
    cases["st_block_reattached"] = (
        sticky_block_reattached(), 2, ["sticky", "max_traction", "snap_tol", "re-attachment"])  # fmt: skip
    cases["st_block_snap_in_step"] = (
        sticky_block_snap_in_step(), 2, ["sticky", "several steps", "snap_tol"])  # fmt: skip
    cases["bk_rigid_tied_nodes"] = (
        rigid_tied_nodes(), 2, ["rigid body", "rigid node set", "rigid_displacement", "rigid_rotation"])  # fmt: skip
    # A rigid body with a component that no condition holds: an unknown
    # (docs/design/rigid_bodies.md). Each is one of the inputs above with one
    # rigid condition taken out. The lid moved through four steps, without
    # the displacement of step 2: z is open in that step, and the lid goes
    # where the block pushes it. The lid with conditions of the model,
    # without the fixed condition of step 2: the rotation that step 1
    # prescribed is open in step 2. The tied nodes, without the rotation of
    # the body: it turns as the block it is tied to lets it.
    cases["bk_rigid_lid_released"] = (
        _without_rigid_bc(rigid_lid(), "down"), 2, ["rigid body", "unknowns", "release", "several steps"])  # fmt: skip
    cases["bk_rigid_lid_reopened"] = (
        _without_rigid_bc(rigid_lid(top=True), "again"), 2, ["rigid body", "unknowns", "release", "several steps"])  # fmt: skip
    cases["rb_spin"] = (
        rigid_spin(), 2, ["rigid body", "unknowns", "DYNAMIC", "rigid_moment", "rigid_force"])  # fmt: skip
    cases["rb_spin_from_zero"] = (
        rigid_spin(from_zero=True), 2, ["rigid body", "unknowns", "DYNAMIC", "initial accelerations", "non-symmetric"])  # fmt: skip
    cases["st_grasp_free_arm"] = (
        sticky_grasp_free_arm(), 2, ["sticky", "rigid body", "unknowns", "DYNAMIC", "rigid_moment"])  # fmt: skip
    cases["bk_rigid_lid_target"] = (
        rigid_lid(release=True), 2, ["rigid body", "unknowns", "rigid_force", "rigid_moment", "TARGET", "relative"])  # fmt: skip
    # The same in dynamic steps: the reaction a TARGET load reads then holds
    # the inertia of the elements at the nodes of the body as well.
    cases["bk_rigid_lid_target_dynamic"] = (
        rigid_lid(release=True).replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>"), 2,
        ["rigid body", "unknowns", "TARGET", "relative", "DYNAMIC"])  # fmt: skip
    cases["bk_rigid_tied_free"] = (
        _without_rigid_bc(rigid_tied_nodes(), "twist"), 2, ["rigid body", "unknowns", "rigid node set"])  # fmt: skip
    # A beam whose time steps fail and are tried again (generate_retries.py).
    from generate_retries import cases as retry_cases

    cases.update(retry_cases())
    # Trusses as chordae, kept in a file of their own (generate_trusses.py).
    from generate_trusses import cases as truss_cases

    cases.update(truss_cases())
    from generate_springs import cases as spring_cases

    cases.update(spring_cases())
    # Prestrain materials (generate_prestrain.py).
    from generate_prestrain import cases as prestrain_cases

    cases.update(prestrain_cases())
    # FEBio's viscoelastic material: history at the integration points (generate_viscoelastic.py).
    from generate_viscoelastic import cases as viscoelastic_cases

    cases.update(viscoelastic_cases())
    # Dynamic steps with alpha_f below 1 (generate_alpha_f.py).
    from generate_alpha_f import cases as alpha_f_cases

    cases.update(alpha_f_cases())
    # The node distance and the linear constraint set (generate_constraints.py).
    from generate_constraints import cases as constraint_cases

    cases.update(constraint_cases())
    # A static step after a dynamic one (generate_static_after_dynamic.py).
    from generate_static_after_dynamic import cases as static_after_dynamic_cases

    cases.update(static_after_dynamic_cases())
    # Tied contact, node on facet (generate_tied.py).
    from generate_tied import cases as tied_cases

    cases.update(tied_cases())
    # Sliding-elastic between two deformable bodies (generate_sliding.py).
    from generate_sliding import cases as sliding_cases

    cases.update(sliding_cases())
    # Tied-elastic contact (generate_tied_elastic.py).
    from generate_tied_elastic import cases as tied_elastic_cases

    cases.update(tied_elastic_cases())
    # The edge-to-edge clip on the forward path (generate_clip.py).
    from generate_clip import cases as clip_cases

    cases.update(clip_cases())
    # The outputs of the clip, rigid bodies, connectors and contact traction (generate_clip_outputs.py).
    from generate_clip_outputs import cases as clip_output_cases

    cases.update(clip_output_cases())
    # Rigid bodies of shell elements, the clip arms among them (generate_rigid_shells.py).
    from generate_rigid_shells import cases as rigid_shell_cases

    cases.update(rigid_shell_cases())
    # The pieces around the clip, Handoff AG4 (generate_clip_adjacent.py).
    from generate_clip_adjacent import cases as clip_adjacent_cases

    cases.update(clip_adjacent_cases())
    # Sliding-elastic with tri3 facets, Handoff AG4 4c (generate_sliding_tri3.py).
    from generate_sliding_tri3 import cases as sliding_tri3_cases

    cases.update(sliding_tri3_cases())
    # A `rigid` node set declared in a step, Handoff AG4 4a (generate_rigid_nodes_in_step.py).
    from generate_rigid_nodes_in_step import cases as rigid_nodes_in_step_cases

    cases.update(rigid_nodes_in_step_cases())
    # Sticky contact by augmented Lagrangian, Handoff AG4e (generate_sticky_auglag.py).
    from generate_sticky_auglag import cases as sticky_auglag_cases

    cases.update(sticky_auglag_cases())
    # Shape enforcement by augmented Lagrangian, handoff AM2 (generate_sliding_auglag.py).
    from generate_sliding_auglag import cases as sliding_auglag_cases

    cases.update(sliding_auglag_cases())
    # The same in a dynamic run (generate_sliding_auglag_dynamic.py).
    from generate_sliding_auglag_dynamic import cases as sliding_auglag_dynamic_cases

    cases.update(sliding_auglag_dynamic_cases())
    # The slide-line by augmented Lagrangian, handoff AM3 (generate_slide_line_auglag.py).
    from generate_slide_line_auglag import cases as slide_line_auglag_cases

    cases.update(slide_line_auglag_cases())
    # A slide-line onto a beam part, and one declared in a step (generate_slide_line_beam.py).
    from generate_slide_line_beam import cases as slide_line_beam_cases

    cases.update(slide_line_beam_cases())
    # Self-contact of a surface under two names (generate_contact_names.py).
    from generate_contact_names import cases as contact_names_cases

    cases.update(contact_names_cases())
    # A target farther away than `search_radius` (generate_search_radius.py).
    from generate_search_radius import cases as search_radius_cases

    cases.update(search_radius_cases())
    # A dynamic step in which nothing moves and no load acts (generate_idle_dynamic.py).
    from generate_idle_dynamic import cases as idle_dynamic_cases

    cases.update(idle_dynamic_cases())
    # A suture on a ring, three ways to hold it (generate_suture_ring.py).
    from generate_suture_ring import cases as suture_ring_cases

    cases.update(suture_ring_cases())
    # An edge moved in one step and held with `relative` in the next (generate_relative_hold.py).
    from generate_relative_hold import cases as relative_hold_cases

    cases.update(relative_hold_cases())
    # FEBio's edge-to-surface sliding contact, small (generate_edge_sliding.py).
    from generate_edge_sliding import cases as edge_sliding_cases

    cases.update(edge_sliding_cases())
    # Its kernel cases, one segment on one facet (generate_edge_contact_febio.py).
    from generate_edge_contact_febio import cases as edge_contact_cases

    cases.update(edge_contact_cases())
    # A small three-step TPVR deployment with the settings of project 152 (generate_tpvr_deploy.py).
    from generate_tpvr_deploy import cases as tpvr_deploy_cases

    cases.update(tpvr_deploy_cases())
    # Shells against closed forms, Handoff X1 (generate_shell_closed_forms.py), with their closed forms.
    from generate_shell_closed_forms import cases as shell_closed_form_cases
    from generate_shell_closed_forms import write_closed_forms

    cases.update(shell_closed_form_cases())
    write_closed_forms()

    # Materials on shells, tri3 and quad4 (generate_shell_materials.py).
    from generate_shell_materials import cases as shell_material_cases

    cases.update(shell_material_cases())

    # A flat patch sewn by its rim and by a dart (generate_patch_constraints.py).
    from generate_patch_constraints import cases as patch_constraint_cases

    cases.update(patch_constraint_cases())

    # Strain energy outputs of shells (generate_shell_energy.py).
    from generate_shell_energy import cases as shell_energy_cases

    cases.update(shell_energy_cases())

    # FEBio's four shell formulations on a pressurised cap, for decision P2 (generate_patch_shell_compare.py).
    from generate_patch_shell_compare import cases as patch_shell_compare_cases

    cases.update(patch_shell_compare_cases())

    # A prestrain from a flat template on a tri3 shell, Handoff X3 (generate_template_prestrain.py).
    from generate_template_prestrain import cases as template_prestrain_cases

    cases.update(template_prestrain_cases())

    # A load curve on a chord's stiffness, and a math force function, Handoff AG2 (generate_chord_switches.py).
    from generate_chord_switches import cases as chord_switch_cases

    cases.update(chord_switch_cases())
    # Must points that repeat (generate_must_points.py).
    from generate_must_points import cases as must_point_cases

    cases.update(must_point_cases())
    # The readings of the TPVR inputs of project 152, Handoff AD (generate_tpvr_readers.py).
    from generate_tpvr_readers import cases as tpvr_reader_cases

    cases.update(tpvr_reader_cases())
    # plot_stride over two steps with failed time steps (generate_plot_stride.py).
    from generate_plot_stride import cases as plot_stride_cases

    cases.update(plot_stride_cases())
    # Element and nodal outputs of the material points, Handoff AG (generate_element_outputs.py).
    from generate_element_outputs import cases as element_output_cases

    cases.update(element_output_cases())

    # A traction, a pressure from a map or a math expression, initial velocities, Handoff AG5 (generate_loads_initial.py).
    from generate_loads_initial import cases as loads_initial_cases

    cases.update(loads_initial_cases())

    index = []
    for name, (text, tier, tags) in cases.items():
        (OUT / f"{name}.feb").write_text(text)
        index.append({"case": name, "tier": tier, "tags": tags})
    (OUT.parent / "cases.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"wrote {len(cases)} input files to {OUT}")


if __name__ == "__main__":
    main()
