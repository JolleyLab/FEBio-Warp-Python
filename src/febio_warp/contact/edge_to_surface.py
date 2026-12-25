# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface contact potential`, as a term of the run path.

Design note: docs/design/contact_in_run.md, section 9a.

FEBio counterpart
    FEEdgeToSurfaceContactPotential, a surface constraint of the Constraints
    section (FENLConstraint): an edge list against a surface, with the law
    of the contact potential.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEEdgeToSurfaceContactPotential.cpp
    Read at commit e4df3f8 (4.13.0), and at a2a2bdac (develop), which
    changed it as below.

        <constraint type="edge-to-surface contact potential" surface="S">
            <kc>, <p>, <R_in>, <R_out>, <R0_min>, <w_tol>
            <edgelist>E</edgelist>            the name of an <Edge> of the mesh
        </constraint>

    The edge elements are two-node line elements with their two integration
    points at their nodes, weight 1 each, and the Jacobian half the length
    of the segment (FE_LINE2NI; FEE2SCPEdge::Update for the current one,
    Init for the reference one since a2a2bdac). The facets have nodal
    integration too: the surface of a surface constraint is built so unless
    its class says otherwise (FESurfaceConstraint::UseNodalIntegration,
    FEModelBuilder::BuildSurface), and this class does not. So a quad4 facet
    has its four points at its nodes with weight 1 (FE_QUAD4NI) and a tri3
    facet its three at its nodes with weight 1/6 (FE_TRI3NI), each with the
    Jacobian at the point (FEE2SCPSurface::Update; FESurface::Init for the
    reference one). The contact
    potential between two surfaces has Gauss points on its facets; this
    interface does not.

    Update: a facet is an active element of an edge element when one pair of
    their integration points is within R_out and passes the reference
    distance test. Unlike the contact potential between two surfaces there
    is no exclusion of neighbors, and no normal test: `w_tol` is declared
    and not used (since a2a2bdac FEBio warns that it is ignored).

    LoadVector, StiffnessMatrix: for every edge element and every one of its
    active facets, every pair of their points adds the force
    phi'(r) e J1 w1 J2 w2 along the unit vector e between them, shared to
    the nodes by the shape functions, with the phi' of the contact
    potential (PotentialDerive: kc / r^p - c2 below R_in, c1 (r - R_out)^2
    up to R_out, zero beyond). J1 w1 J2 w2 are the weights: through FEBio
    4.13.0 those of the current configuration (m_Jt), not differentiated;
    since a2a2bdac those of the reference configuration (m_J0), so that the
    stiffness is the derivative of the force, as FEBio's commit 95d1998a
    did for the contact potential between surfaces.

What FEBio's commit a2a2bdac changed, and how it is followed here
    1. The weights, as above: contact="febio-dev" (the default) has the
       reference ones, contact="febio-4.13" the current ones of 4.13.0;
       one value of `contact` governs both interfaces.
    2. R0_min: the squared reference distance of a point pair is compared
       with R0_min squared, so R0_min is a distance, as between surfaces
       (4.13.0 compared it with R0_min). Built for "febio-dev" as there:
       per element pair (contact/search.py, `element_gate`), with the edge
       segment as the primary element. Refused with "febio-4.13".
    3. A warning when w_tol is not zero. Nothing to do: it is ignored here
       and the coverage report says so.
    4. After the search, a point pair of an active element pair at a
       distance of exactly zero throws NegativeJacobianDetected, and the
       step is cut. Here `update` returns NEGATIVE_JACOBIAN in that case,
       which rejects the iterate and cuts the step the same way. With
       "febio-4.13" such a pair adds nothing, as before.
    The traction of an edge point (m_tc, an output) is scaled by m_J0 / m_Jt
    since then. This interface has no point output here (`results` has the
    pair count and the energy), so nothing follows from that.

Same as FEBio
    The points, the weights and the law. With R0_min = 0 every pair of an
    edge point and a facet point within R_out is summed once (an element
    pair with a point pair in range is always active, and points beyond
    R_out add nothing, so the activation changes nothing). With R0_min above
    zero ("febio-dev" only) every point pair of an active element pair.

How it is built
    From the pieces of the contact potential between surfaces
    (contact/potential.py): the points of the edge by the nodal rule
    (contact/points.py, `segment_points(rule="nodal")`), the points of the
    surface by FEBio's nodal facet rules, one class of pairs between the two, the
    pair search on the device at every update, FEBio's weights of the law
    asked for, and the tangent in a matrix of its own (as
    ContactPotentialInRun).

Not implemented, and refused
    R0_min above zero with the law of 4.13.0, which compared the squared
    reference distance with R0_min (corrected in FEBio develop by
    a2a2bdac), and with the smooth form. A load curve on any setting, kc
    included: FEBio follows one on each of its numbers. Facets other than
    quad4 and tri3.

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
    state, and the pair search is not differentiated. With "febio-4.13" the
    current weights are not differentiated either, so gradients are refused
    where it has pairs. `kc` is a parameter of the system
    ("<name of the constraint>.kc").
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED, curves_not_followed
from ..materials.status import NEGATIVE_JACOBIAN, OK
from .in_run import (
    FEBIO_TIERS,
    FEBIO_WARP_ONLY,
    SMOOTH_POINT_SPACING,
    SMOOTH_SKIN,
    TIERS,
    _mask_rows_and_columns,
    _positions,
    _stiffness_table,
    add_force_off_rigid_nodes,
)
from .points import (
    ContactPoints,
    quad_facet_points,
    quad_facet_points_by_size,
    segment_points,
    tri_facet_points,
)
from .potential import ContactPotential, from_febio_block
from .search import element_reaches

TYPE = "edge-to-surface contact potential"
#: The smooth form as a type of its own in an input. FEBio-Warp only.
SMOOTH_TYPE = "smooth edge-to-surface contact potential"
TYPES = (TYPE, SMOOTH_TYPE)
_SETTINGS = ("kc", "p", "R_in", "R_out", "R0_min", "w_tol", "edgelist")
#: What the smooth type reads beside them.
_SMOOTH_SETTINGS = ("radius", "points_per_segment")


def tier_of(record, contact: str = "febio-dev") -> str:
    """The form one constraint runs: "smooth" where the input names the
    smooth type or the run is built with contact="smooth", else FEBio's as
    the run asks for it ("febio-dev" or "febio-4.13"): one value of
    `contact` governs this interface and the contact potential between
    surfaces."""
    if record.type == SMOOTH_TYPE or contact == "smooth":
        return "smooth"
    if contact not in FEBIO_TIERS:
        raise ValueError(f"contact must be one of {TIERS}, got {contact!r}")
    return contact


@wp.kernel
def _zero_distance_pairs(
    grid: wp.uint64,
    pts: wp.array(dtype=wp.vec3d),
    normals: wp.array(dtype=wp.vec3d),
    ref_pts: wp.array(dtype=wp.vec3d),
    body: wp.array(dtype=int),
    search_radius: wp.float64,
    gate: int,
    point_element: wp.array(dtype=int),
    element_points: wp.array2d(dtype=int),
    r_out: wp.float64,
    r0_min: wp.float64,
    count: wp.array(dtype=int),
):
    """count += 1 for each point of the surface at a distance of exactly
    zero from edge point i (one thread per edge point, the edge being body
    0), where FEBio sums that pair: its segment and facet are an active
    element pair. With R0_min 0 they always are (the pair itself is within
    R_out); with R0_min above zero, when the pair itself is at least R0_min
    apart in the reference configuration or another point pair of the two
    elements activates them (`element_reaches`). FEBio since a2a2bdac
    throws NegativeJacobianDetected there (FEEdgeToSurfaceContactPotential::
    Update). The pair list cannot hold such a pair: the search never pairs
    coincident points (contact/search.py, `pair_active`), so the grid of
    the search is queried here."""
    i = wp.tid()
    if body[i] != 0:
        return
    q = wp.hash_grid_query(grid, pts[i], search_radius)
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        if body[j] == 1 and wp.length(pts[i] - pts[j]) == wp.float64(0.0):
            on = int(1)
            if gate != 0:
                on = int(0)
                if wp.length(ref_pts[i] - ref_pts[j]) >= r0_min:
                    on = 1
                elif (
                    element_reaches(
                        i, j, pts, normals, ref_pts, point_element, element_points, r_out, wp.float64(0.0), r0_min
                    )
                    != 0
                ):
                    on = 1
            if on != 0:
                wp.atomic_add(count, 0, 1)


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
    curves = curves_not_followed(record, (), model)
    if curves:
        return NOT_SUPPORTED, curves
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
    r0_min = float(record.get("R0_min", 0.0))
    if r0_min < 0.0:
        return NOT_SUPPORTED, "R0_min must not be negative"
    if smooth and r0_min != 0.0:
        return NOT_SUPPORTED, "R0_min above zero: not built for the smooth form"
    if smooth:
        if float(record.get("radius", 0.0)) < 0.0:
            return NOT_SUPPORTED, "radius must not be negative"
        if int(record.get("points_per_segment", 2)) < 1:
            return NOT_SUPPORTED, "points_per_segment must be at least 1"
        return IMPLEMENTED, (
            f"{FEBIO_WARP_ONLY}. The smooth form of the edge-to-surface contact potential: reference weights, "
            "an exact tangent, a wire radius; for gradients"
        )
    note = (
        "pairs found at every iterate; tangent in a matrix of its own; weights of the reference configuration, as "
        'FEBio develop since its commit a2a2bdac (contact="febio-4.13": the current ones of FEBio 4.13.0)'
    )
    if r0_min > 0.0:
        note += (
            "; R0_min a reference distance per element pair, as FEBio develop since a2a2bdac (refused with "
            'contact="febio-4.13", where FEBio compared the squared distance with it)'
        )
    if float(record.get("w_tol", 0.0)) != 0.0:
        note += "; w_tol has no effect, as in FEBio, which declares it for this interface, does not use it, and warns"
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
        smooth = tier == "smooth"
        r0_min = float(block.get("R0_min", 0.0))
        if r0_min > 0.0 and tier != "febio-dev":
            raise ValueError(
                f"{self.name}: R0_min above zero is built for FEBio's law since its commit a2a2bdac only "
                f'(contact="febio-dev"); with contact="{tier}" it is refused'
            )
        #: FEBio's rule of activation by element pair, with R0_min above zero
        #: (module notes, change 2).
        self.element_pairs = r0_min > 0.0
        #: FEBio's check of a pair at zero distance (module notes, change 4).
        self.zero_distance_check = tier == "febio-dev"
        self.r0_min = r0_min
        params, kwargs, rule = from_febio_block(block, scale=1.0, weight_mode=FEBIO_TIERS.get(tier, "reference"))
        kwargs["exclusion"] = "none"  # FEBio excludes nothing here, neighbors included
        self.r_out = float(np.max(params.r_out))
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
        # The element of each point, numbered over the segments and then the
        # facets, for the rule by element pair.
        point_element = [np.asarray(sets[0].element)]
        first = len(segments)
        for kind, build, option in rules:
            facets = [entry[f] for f, t in zip(surface.facets, surface.facet_types) if t == kind]
            if facets:
                sets.append(build(np.array(facets, dtype=np.int32), X, 1, **option))
                point_element.append(first + np.asarray(sets[-1].element))
                first += len(facets)
        points = ContactPoints.concatenate(sets)
        if self.element_pairs:
            point_element = np.concatenate(point_element).astype(np.int32)
            counts = np.bincount(point_element, minlength=first)
            element_points = np.full((first, int(counts.max())), -1, dtype=np.int32)
            order = np.argsort(point_element, kind="stable")
            rank = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
            element_points[point_element[order], rank] = order
            # The segment of the edge is the primary element (body 0); there
            # is no normal test (w_tol 0 above).
            kwargs["element_gate"] = (point_element, element_points, r0_min, 0)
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
        self._K_unmasked = None

    @property
    def pairs(self) -> int:
        """Point pairs within R_out at the last `update`. With a margin on
        the list (the smooth form) the list holds pairs beyond R_out too,
        and those that act are counted."""
        if self.candidates and (self.potential.search.skin > 0.0 or self.element_pairs):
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
        if self.zero_distance_check:
            s = self.potential.search
            count = wp.zeros(1, dtype=int, device=self.device)
            if self.element_pairs:
                tables = (s.point_facet, s.facet_points)
            else:
                tables = (s.body, wp.zeros((1, 1), dtype=int, device=self.device))  # not read without the gate
            wp.launch(
                _zero_distance_pairs,
                dim=s.n_pts,
                inputs=[
                    s.grid.id, s.pts, s.normals, s.ref_pts, s.body, s.search_radius, int(self.element_pairs),
                    *tables, self.r_out, self.r0_min,
                ],
                outputs=[count],
                device=self.device,
            )  # fmt: skip
            if int(count.numpy()[0]):
                # FEBio: NegativeJacobianDetected, and the step is cut.
                return NEGATIVE_JACOBIAN
        return OK

    def residual(self, state: State, history, out: wp.array) -> None:
        """out += f, the repulsive nodal forces: an external force (none on
        the nodes of a rigid body with unknowns, as in FEBio:
        in_run.add_force_off_rigid_nodes)."""
        add_force_off_rigid_nodes(self, lambda f: self.potential.energy_force(self.x, f), out)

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

    def apply_own_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha K x with the unconstrained tangent over the current
        pairs (System.apply_tangent adds it to that of the block buffer).
        What the first right-hand side of a step needs where a node of a
        pair is prescribed, as those of a rigid body that the input moves:
        FEBio moves K times the prescribed increment to the right-hand side
        (FERigidSolver::RigidStiffnessSolid for the nodes of a body), and
        `contact_matrix` returns K with those columns zeroed. Formed again
        here, at the positions of the last `update`, so that the matrix
        Newton factors is not kept twice."""
        if self.candidates == 0:
            return
        self.potential.search.update_points(self.x)
        self._K_unmasked = K = self.potential.hessian_bsr(dest=self._K_unmasked)
        if K.nnz_sync() == 0:
            return
        warp.sparse.bsr_mv(K, x, y, alpha=alpha, beta=1.0)

    def results(self) -> dict:
        """Outputs at the last residual, kept per state under the name of
        the constraint."""
        return {"pairs": self.pairs, "energy": self.potential.energy_value() if self.pairs else 0.0}
