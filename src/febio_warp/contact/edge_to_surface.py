# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface contact potential`, as a term of the run path.

TEMPLATE (device foundations, November 2026). Design note:
docs/design/contact_in_run.md.

FEBio counterpart
    FEEdgeToSurfaceContactPotential, a surface constraint of the Constraints
    section (FENLConstraint): an edge list against a surface, with the law
    of the contact potential.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEEdgeToSurfaceContactPotential.cpp
    Read at commit e4df3f8.

        <constraint type="edge-to-surface contact potential" surface="S">
            <kc>, <p>, <R_in>, <R_out>, <R0_min>, <w_tol>
            <edgelist>E</edgelist>            the name of an <Edge> of the mesh
        </constraint>

    The edge elements are two-node line elements with their two integration
    points at their nodes, weight 1 each, and the Jacobian half the current
    length (FE_LINE2NI; FEE2SCPEdge::Update). The facets have nodal
    integration too: the surface of a surface constraint is built so unless
    its class says otherwise (FESurfaceConstraint::UseNodalIntegration,
    FEModelBuilder::BuildSurface), and this class does not. So a quad4 facet
    has its four points at its nodes with weight 1 (FE_QUAD4NI) and a tri3
    facet its three at its nodes with weight 1/6 (FE_TRI3NI), each with the
    current Jacobian at the point (FEE2SCPSurface::Update). The contact
    potential between two surfaces has Gauss points on its facets; this
    interface does not.

    Update: a facet is an active element of an edge element when one pair of
    their integration points is within R_out and passes the reference
    distance test. Unlike the contact potential between two surfaces there
    is no exclusion of neighbors, and no normal test: `w_tol` is declared
    and not used.

    LoadVector, StiffnessMatrix: for every edge element and every one of its
    active facets, every pair of their points adds the force
    phi'(r) e J1 w1 J2 w2 along the unit vector e between them, shared to
    the nodes by the shape functions, with the phi' of the contact
    potential (PotentialDerive: kc / r^p - c2 below R_in, c1 (r - R_out)^2
    up to R_out, zero beyond).

Same as FEBio
    The points, the weights and the law, with R0_min = 0: every pair of an
    edge point and a facet point within R_out is summed once. (With R0_min
    0 an element pair with a point pair in range is always active, and
    points beyond R_out add nothing, so the activation changes nothing.)

How it is built
    From the pieces of the contact potential between surfaces
    (contact/potential.py): the points of the edge by the nodal rule
    (contact/points.py, `segment_points(rule="nodal")`), the points of the
    surface by FEBio's nodal facet rules, one class of pairs between the two, the
    pair search on the device at every update, FEBio's current weights, and
    the tangent in a matrix of its own (as ContactPotentialInRun).

Not implemented, and refused
    R0_min above zero. FEBio compares the *square* of the reference distance
    of a point pair with R0_min there (`L12 = (R2 - R1).norm2()`), where the
    contact potential between surfaces compares the distance, and the
    reference positions of the facet points it reads are not set by this
    class. Whether either is meant is a question for the FEBio developers
    (docs/design/open_questions.md); until then the setting is refused, not
    guessed. A `kc` on a load curve. Facets other than quad4 and tri3.

The smooth form: a wire against a surface, for gradients
    `smooth edge-to-surface contact potential` is not a FEBio type. It is
    the same interface with the smooth form of the law that the contact
    potential between surfaces has (contact/in_run.py, tier "smooth"), for
    a wire or a beam against tissue:

    - Weights from the reference configuration, so the contact energy is a
      smooth function of the positions, its tangent is its exact second
      derivative, and pairs enter and leave at zero force and stiffness.
      The adjoint is then exact at the pairs of the converged state.
    - `radius`: the radius of the wire. The distance of a pair is taken
      from the surface of the wire and not from its centerline (a point of
      the edge is a sphere of that radius, the edge a capsule). FEBio has
      no such setting; with it R_in and R_out are distances between the
      wire's surface and the tissue. Zero by default.
    - `points_per_segment`: Gauss points along each edge element, 2 by
      default, in place of FEBio's two points at its nodes; and Gauss
      points on the facets, with a finer lattice on facets large beside
      R_out, as the smooth surface form has.
    - The list of pairs is kept with a margin, and a step in which a node
      moves farther than R_out in one iterate is rejected, as there.

    A run built with contact="smooth" (the preset of this code) runs
    FEBio's type in this form too, with a radius of zero.

    The force acts on the displacement of the edge's nodes. On a beam that
    is a force on its centerline: no moment, and no friction.

Gradients
    As for the contact potential in a run with FEBio's form of the law: the
    adjoint solves with the contact tangent at the pairs of the converged
    state, the pair search is not differentiated, and FEBio's current
    weights are not differentiated either, so the gradient is that of the
    pairs and weights held. `kc` is a parameter of the system
    ("<name of the constraint>.kc").
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from .in_run import (
    FEBIO_WARP_ONLY,
    SMOOTH_POINT_SPACING,
    SMOOTH_SKIN,
    _mask_rows_and_columns,
    _positions,
    _stiffness_table,
)
from .points import (
    ContactPoints,
    quad_facet_points,
    quad_facet_points_by_size,
    segment_points,
    tri_facet_points,
)
from .potential import ContactPotential, from_febio_block

TYPE = "edge-to-surface contact potential"
#: The smooth form as a type of its own in an input. FEBio-Warp only.
SMOOTH_TYPE = "smooth edge-to-surface contact potential"
TYPES = (TYPE, SMOOTH_TYPE)
_SETTINGS = ("kc", "p", "R_in", "R_out", "R0_min", "w_tol", "edgelist")
#: What the smooth type reads beside them.
_SMOOTH_SETTINGS = ("radius", "points_per_segment")


#: The weights of FEBio's form of this constraint. FEBio's commit 95d1998a
#: (develop, December 2, 2026) moved its contact potential between surfaces
#: to the weights of the reference surface; FEEdgeToSurfaceContactPotential
#: keeps those of the current surface (m_Jt) at that commit, and Steve Maas
#: notes that it likely has the same problem. So FEBio's form here keeps the
#: current weights under every value of `contact`, "febio-dev" included;
#: following FEBio's fix, when it comes, is this line ("reference") and a new
#: reference. The coverage report says so (`inspect_constraint`).
FEBIO_WEIGHT_MODE = "current"


def tier_of(record, contact: str = "febio-dev") -> str:
    """The form one constraint runs: "smooth" where the input names the
    smooth type or the run is built with contact="smooth", else FEBio's
    ("febio", with FEBIO_WEIGHT_MODE, whichever FEBio law the run asks for
    between surfaces)."""
    return "smooth" if record.type == SMOOTH_TYPE or contact == "smooth" else "febio"


_FACETS = ("quad4", "tri3")


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is
    not an edge-to-surface contact potential."""
    if record.type not in TYPES:
        return None
    smooth = record.type == SMOOTH_TYPE
    known = _SETTINGS + (_SMOOTH_SETTINGS if smooth else ())
    unknown = [c.tag for c in record.children if c.tag not in known]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    surface = model.mesh.surfaces.get(record.attrs.get("surface", ""))
    if surface is None:
        return NOT_SUPPORTED, f"surface {record.attrs.get('surface')!r} not resolved"
    if any(t not in _FACETS for t in surface.facet_types):
        return NOT_SUPPORTED, "the surface has facets other than quad4 and tri3"
    try:
        if len(model.mesh.edge(str(record.get("edgelist")))) == 0:
            return NOT_SUPPORTED, f"edge {record.get('edgelist')!r} has no segments"
    except (KeyError, ValueError) as err:
        return NOT_SUPPORTED, f"edgelist: {err}"
    kc = record.child("kc")
    if kc is None or not isinstance(kc.value, (int, float)):
        return NOT_SUPPORTED, "no kc"
    if kc.attrs.get("lc"):
        return NOT_SUPPORTED, "kc on a load curve"
    if float(record.get("R0_min", 0.0)) != 0.0:
        return (
            NOT_SUPPORTED,
            "R0_min above zero: FEBio compares the squared reference distance with it here; not followed until "
            "the FEBio developers say it is meant",
        )
    if smooth:
        if float(record.get("radius", 0.0)) < 0.0:
            return NOT_SUPPORTED, "radius must not be negative"
        if int(record.get("points_per_segment", 2)) < 1:
            return NOT_SUPPORTED, "points_per_segment must be at least 1"
        return IMPLEMENTED, (
            f"{FEBIO_WARP_ONLY}. The smooth form of the edge-to-surface contact potential: reference weights, "
            "an exact tangent, a wire radius; for gradients"
        )
    note = "pairs found at every iterate; tangent in a matrix of its own"
    if FEBIO_WEIGHT_MODE == "current":
        note += (
            "; weights of the current surface, as FEBio has them for this interface through its commit 95d1998a "
            "(the contact potential between surfaces has reference weights since then)"
        )
    if float(record.get("w_tol", 0.0)) != 0.0:
        note += "; w_tol has no effect, as in FEBio, which declares it for this interface and does not use it"
    return IMPLEMENTED, note


class EdgeToSurfacePotential(Term):
    """One `edge-to-surface contact potential` constraint of a model."""

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"

    def __init__(self, record, model, fields, device, tier: str | None = None):
        self.name = record.name or record.type
        self.tier = tier = tier_of(record) if tier is None else tier
        self.device = device
        self.n = fields.count
        own = ("edgelist", *_SMOOTH_SETTINGS)
        block = {c.tag: c.value for c in record.children if c.value is not None and c.tag not in own}
        block["w_tol"] = 0.0  # declared and not used by FEBio for this interface
        params, kwargs, rule = from_febio_block(block, scale=1.0, weight_mode=FEBIO_WEIGHT_MODE)
        kwargs["exclusion"] = "none"  # FEBio excludes nothing here, neighbors included
        self.r_out = float(np.max(params.r_out))
        smooth = tier == "smooth"
        #: The radius of the wire (the smooth form only; zero in FEBio's).
        self.radius = float(record.get("radius", 0.0)) if smooth else 0.0
        if smooth:
            kwargs["weight_mode"] = "reference"
            kwargs["skin"] = SMOOTH_SKIN * self.r_out
        #: A rule of this code, not of FEBio: on for the smooth form.
        self.step_rule = smooth
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        segments = entry[model.mesh.edge(str(record.get("edgelist")))]
        if smooth:
            count = int(record.get("points_per_segment", 2))
            sets = [segment_points(segments, X, 0, n_per_segment=count, radius=self.radius, rule="gauss")]
        else:
            sets = [segment_points(segments, X, 0, rule="nodal")]
        surface = model.mesh.surfaces[record.attrs["surface"]]
        if smooth:
            # Gauss points on the facets, more of them on a facet that is
            # large beside R_out (contact/in_run.py, SMOOTH_POINT_SPACING).
            quad = (quad_facet_points_by_size, dict(n_per_edge=rule["quad_n_per_edge"]))
            if SMOOTH_POINT_SPACING:
                quad[1]["max_spacing"] = SMOOTH_POINT_SPACING * self.r_out
            else:
                quad = (quad_facet_points, quad[1])
            rules = (("quad4", *quad), ("tri3", tri_facet_points, dict(order=rule["tri_order"])))
        else:
            # Nodal integration on the facets (the module docstring says why).
            rules = (
                ("quad4", quad_facet_points, dict(n_per_edge=2, rule="nodal")),
                ("tri3", tri_facet_points, dict(order="nodal")),
            )
        for kind, build, option in rules:
            facets = [entry[f] for f, t in zip(surface.facets, surface.facet_types) if t == kind]
            if facets:
                sets.append(build(np.array(facets, dtype=np.int32), X, 1, **option))
        points = ContactPoints.concatenate(sets)
        #: Number of points of the edge (the first of the point set).
        self.edge_points = sets[0].count
        pair_class = np.array([[-1, 0], [0, -1]])  # the edge against the surface only
        self.potential = ContactPotential(points, params, pair_class, X, self.n, device=device, **kwargs)
        self.kc = wp.array([float(record.get("kc"))], dtype=wp.float64, device=device, requires_grad=True)
        self._per_kc = wp.array(params.scale / params.r_out**params.p, dtype=wp.float64, device=device)
        self.X = wp.array(X, dtype=wp.vec3d, device=device)
        # With a gradient, so that a tape over `update` and `residual`
        # carries the dependence of the contact force on the displacements.
        self.x = wp.zeros(self.n, dtype=wp.vec3d, device=device, requires_grad=True)
        self.candidates = 0
        self._K = None

    @property
    def pairs(self) -> int:
        """Point pairs within R_out at the last `update`. With a margin on
        the list (the smooth form) the list holds pairs beyond R_out too,
        and those that act are counted."""
        if self.candidates and self.potential.search.skin > 0.0:
            return self.potential.active_pairs()
        return self.candidates

    #: Whether a step in which a node moves farther than R_out in one iterate
    #: is rejected. A rule of this code, not of FEBio: set per interface
    #: when it is built (on for the smooth form, off for FEBio's, where
    #: FEBio leaves the step to the line search), and on for every
    #: interface with contact_step_limit="R_out" of `build_system`.

    #: The largest move of a node in one iterate that the interface accepts,
    #: or None without the rule. Beyond R_out an edge point could pass
    #: through the surface unseen (as for the contact potential).
    @property
    def max_move(self) -> float | None:
        return self.r_out if self.step_rule else None

    def update(self, state: State) -> int:
        wp.launch(
            _stiffness_table,
            dim=len(self._per_kc),
            inputs=[self.kc, 1.0, self._per_kc],
            outputs=[self.potential.tables[0]],
            device=self.device,
        )
        wp.launch(_positions, dim=self.n, inputs=[self.X, state.u], outputs=[self.x], device=self.device)
        self.candidates = self.potential.build_pairs(self.x)
        return OK

    def residual(self, state: State, history, out: wp.array) -> None:
        """out += f, the repulsive nodal forces: an external force."""
        self.potential.energy_force(self.x, out)

    def linearize(self, state: State, history, exact: bool = False):
        return None  # see contact_matrix

    def parameters(self) -> dict:
        return {"kc": self.kc}

    def contact_matrix(self, free: wp.array):
        """The tangent over the current pairs as a block matrix with the
        constrained rows and columns zeroed, or None without pairs."""
        if self.candidates == 0:
            return None
        self.potential.search.update_points(self.x)
        self._K = K = self.potential.hessian_bsr(dest=self._K)
        nnz = K.nnz_sync()
        if nnz == 0:
            return None
        wp.launch(
            _mask_rows_and_columns,
            dim=nnz,
            inputs=[K.uncompress_rows()[:nnz], K.columns[:nnz], free, K.values[:nnz]],
            device=self.device,
        )
        return K

    def results(self) -> dict:
        """Outputs at the last residual, kept per state under the name of
        the constraint."""
        return {"pairs": self.pairs, "energy": self.potential.energy_value() if self.pairs else 0.0}
