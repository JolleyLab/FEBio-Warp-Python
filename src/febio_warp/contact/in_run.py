"""The contact potential as a term of the run path.

Design note: docs/design/contact_in_run.md.

FEBio counterpart
    FEContactPotential as FESolidSolver2 drives it: Update (surface points,
    search, active pairs), ContactForces and ContactStiffness after the
    domains and loads, and BuildMatrixProfile, which adds the active pairs to
    the matrix profile.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEContactPotential.cpp

    Its search is a uniform grid through a2a2bdac and a hierarchy of
    bounding volumes since f1a2b86; for quad4 and tri3 the pairs are the same.

Same as FEBio
    The interface owns its two surfaces, its search and its law. The pairs
    are found again at every iterate. The contact force enters the residual
    as an external force (FEBio's sign, as every other term here).

Different, and why
    The contact blocks do not go into the system's block buffer. Their
    pattern follows the pairs, and the buffer's pattern is fixed for the life
    of the system. They form a matrix of their own (`contact_matrix`), which
    the system adds to the structural matrix before the solve
    (System.constrained_matrix). Only that small matrix is rebuilt.

What is connected here
    Points from the model's SurfacePair; the interface as a Term; its blocks
    in a matrix of their own; with the smooth form, or with
    contact_step_limit="R_out", the rule that no node may move farther than
    R_out in one iterate (the step is then cut).

`w_tol` and `R0_min`
    With FEBio's form of the law (tiers "febio-dev" and "febio-4.13") the
    two tests are FEBio's:
    they decide which element pairs are active. Element e2 is an active
    element of the primary element e1 when one integration point of e1 and
    one of e2 are within R_out, at least R0_min apart in the reference
    configuration, and the unit vector between them has a component of at
    least w_tol along the current normal at the point of e1
    (FEContactPotential::Update). Every point pair of an active element
    pair is then summed (ElementForce), with no normal test of its own.
    R0_min is a test of the element pair only with "febio-4.13"; with
    "febio-dev" a point pair closer than R0_min in the reference
    configuration is left out as well, as in FEBio develop since its commit
    f1a2b86. The pair
    list holds every point pair within R_out that topology does not
    exclude, and the search writes for each how often FEBio sums it
    (contact/search.py, `flag_pairs_by_element`): 0 or 1 between two
    surfaces; 0, 1 or 2 where one surface is in contact with itself, since
    each of the two ordered element pairs is active by its own normals.
    The smooth tier has neither of these: no normal test, and R0_min per
    point pair (TIERS).

Not yet
    The projected tangent as a fallback.

Gradients
    The adjoint solves with the system matrix, contact tangent included,
    with the pairs of the converged state (sensitivity/adjoint.py). That is
    exact with the "smooth" tier below, and with FEBio's form for a fixed
    set of pairs only under "febio-dev" (reference weights); not with
    "febio-4.13", whose current weights are not differentiated. The pair
    search is not differentiated. Smooth measures of contact for objectives
    are in contact/objectives.py. `kc` is a parameter of the system (a device
    array of one number, "interface name.kc"). Its gradient is that of an
    output of the displacements, through the solution (checked against
    central differences, tests/test_parameter_load_curves.py). An output
    that reads the contact tractions (the measures of contact/objectives.py)
    depends on kc directly as well, and that direct part dJ/d(kc) is NOT in
    the adjoint: its "interface name.kc" entry is then wrong and is not to
    be used (the measures warn; their other entries are right). The radii
    and the exponent are not connected in a run.

A load curve on kc
    FEBio scales the kc of the input by its load curve at the time being
    solved and derives the constants of the law from that value at every
    update (FEContactPotential::Update), so the whole law is proportional to
    it; at kc <= 0 the interface does nothing (LoadVector and
    StiffnessMatrix return). Here the kc of the input stays in its device
    array and the curve value is a factor passed beside it: one small launch
    per update writes the stiffness table of the law from the two, on the
    tape when there is one, so the gradient reaches the kc of the input.
    A curve on any other setting is refused. FEBio follows one on p, R_in,
    R_out, R0_min and w_tol, and stops on one on the rest, which are not
    plain doubles or are hidden (FEParam::IsVolatile).
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..constraints.rigid_parts import moving_rigid_nodes
from ..coverage import IMPLEMENTED, NOT_SUPPORTED, curves_not_followed
from ..materials.status import OK
from .gap import febio_point_gap, point_pressure, point_traction
from .intersections import FacetIntersections
from .points import ContactPoints, quad_facet_points, quad_facet_points_by_size, tri_facet_points
from .potential import ContactPotential, from_febio_block

TYPE = "contact potential"
#: The smooth form of the law as a type of its own in an input. FEBio-Warp
#: only: FEBio has no such interface and will not read an input that names
#: it. The settings are those of `contact potential` (kc, p, R_in, R_out,
#: R0_min), without the normal test: w_tol above zero is refused.
SMOOTH_TYPE = "smooth contact potential"
TYPES = (TYPE, SMOOTH_TYPE)
#: What the coverage report says of an interface of SMOOTH_TYPE.
FEBIO_WARP_ONLY = "not a FEBio contact interface: FEBio-Warp only, FEBio will not read this input"

#: The forms of the law a run can use (decisions K6 and K7 of
#: docs/design/contact_in_run.md).
#:
#: The input decides (`tier_of`): a `contact potential` runs FEBio's law, as
#: the run asks for it ("febio-dev" unless contact="febio-4.13"), and a
#: `smooth contact potential` runs "smooth". A run built with
#: contact="smooth", which the preset of this code includes
#: (`--preset febio_warp`; analysis/choices.py), runs every contact
#: potential as "smooth". FEBio's law is the default, since an input is run
#: as FEBio runs it (issue 70).
#:
#:   "febio-dev"   FEBio's as on FEBio develop since commit 95d1998a:
#:                 the normal test w_tol, and weights of
#:                 the reference surface (FEContactPotential: m_J0 w in place
#:                 of m_Jt w). For a fixed set of pairs the force is the
#:                 gradient of an energy and the stiffness is its derivative.
#:                 What a `contact potential` of an input runs.
#:                 A point pair closer than R0_min in the reference
#:                 configuration is left out, as since commit f1a2b86.
#:   "febio-4.13"  FEBio's through 4.13.0: the same but for two things. The
#:                 weights are those of the current surface and are not
#:                 differentiated, so the stiffness is not the derivative of
#:                 the force; and R0_min tests the element pair only. Kept by
#:                 name for the stored references.
#:   "smooth"      For a GPU and for gradients. No normal test: a pair is excluded by topology
#:                 (elements that share a node) and by the distance of its points
#:                 in the reference configuration, at least SMOOTH_EXCLUSION
#:                 times R_out, as the original formulation does for self-contact
#:                 (Kamensky et al. 2018, R_self; FEBio's R0_min). Weights from
#:                 the reference configuration. Neither depends on the solution,
#:                 so the contact energy is smooth in the positions, its tangent
#:                 is its exact second derivative, and pairs enter and leave at
#:                 zero force and zero stiffness.
TIERS = ("febio-dev", "febio-4.13", "smooth")
#: The tiers of FEBio's form of the law, and the weights of each
#: (contact/potential.py, `weight_mode`).
FEBIO_TIERS = {"febio-dev": "reference", "febio-4.13": "current"}
#: Reference-distance exclusion of the smooth tier, in units of R_out. On
#: the open mitral input (mesh spacing about R_out) 1.0 leaves in-plane
#: pairs of one leaflet active and 1.5 to 3 give one and the same result.
SMOOTH_EXCLUSION = 1.5
#: Margin of the pair list of the smooth tier, in units of R_out
#: (contact/search.py, "A margin on the list"). The list is kept while no
#: contact point has moved farther than half of it, and with the list the
#: sparsity pattern of the contact tangent, which a direct solver would
#: otherwise analyse again at every change. It does not change a result: the
#: pairs it adds are beyond R_out and contribute nothing. Not used with
#: FEBio's form of the law, whose normal test selects pairs by the state.
SMOOTH_SKIN = 0.2
#: Largest spacing of the contact points of the smooth tier on a quad4 facet,
#: in units of R_out, or None for FEBio's rule on every facet. A facet whose
#: longest edge is more than twice this gets a regular sub-lattice of points
#: at this spacing in place of FEBio's 2 x 2 Gauss points
#: (contact/points.py, quad_facet_points_by_size); the others keep FEBio's
#: rule. On the open mitral input, facets of opposing leaflets pass through
#: each other for a short time where elements are three times R_out across,
#: with FEBio's rule everywhere (docs/design/contact_in_run.md, section 6).
SMOOTH_POINT_SPACING = 1.0
#: Whether the results of every converged state carry the number of facet
#: pairs of the interface that intersect (contact/intersections.py). A
#: check, not a force: it does not change a solution.
COUNT_INTERSECTIONS = True
#: The same margin for FEBio's form of the law. Zero, the default, selects
#: the pairs again at every update, as FEBio does. Above zero the list is
#: kept as for the smooth tier and the normal test `w_tol` is applied when
#: the pairs are evaluated (contact/search.py): the pairs that act are the
#: same, the order of summation is not, so results agree to round-off and
#: an iteration count may differ where a threshold is met closely. Left at
#: zero until that has been measured on the FEBio comparisons.
FEBIO_SKIN = 0.0
#: The place in FEBio's integration rule of each point of a facet, in the
#: order of contact/points.py, by facet type and number of points
#: (FECore/FEElementTraits.cpp: FEQuad4G4, FEQuad4G16, FETri3G3, FETri3G7).
#: Only the `contact gap` depends on it (contact/gap.py). In points.py the
#: second coordinate of a quad4 runs fastest; in FEQuad4G16 the first does,
#: and FEQuad4G4 goes around: (-,-), (+,-), (+,+), (-,+). FETri3G7 has the
#: center, then the points near nodes 2, 3 and 1, then those opposite
#: nodes 1, 3 and 2; points.py has the center, those opposite nodes 1, 2
#: and 3, then those near them.
FEBIO_POINT_ORDER = {
    ("quad4", 4): np.array([0, 3, 1, 2], dtype=np.int32),
    ("quad4", 16): np.arange(16, dtype=np.int32).reshape(4, 4).T.ravel(),
    ("tri3", 3): np.arange(3, dtype=np.int32),
    ("tri3", 7): np.array([0, 4, 6, 5, 3, 1, 2], dtype=np.int32),
}
_FACETS = ("quad4", "tri3")
#: The settings `inspect_contact` and the term read. Any other is refused by
#: name, so that a setting is never passed over without a word.
_SETTINGS = (
    "laugon",
    "kc",
    "p",
    "R_in",
    "R_out",
    "R0_min",
    "w_tol",
    "check_intersections",
    "integration_rule",
    "exclude_neighbors",
)
#: Hidden parameters every contact interface of FEBio inherits
#: (FEContactInterface) and FEContactPotential does not use.
_NO_EFFECT = ("penalty_sf", "max_penalty_sf")


def _surface_pair(record, model):
    """Names of the primary and secondary surfaces of the interface, or None
    (model.Mesh.surface_pair, which also reads a pair of part lists)."""
    return model.mesh.surface_pair(record.attrs.get("surface_pair"))


def tier_of(record, contact: str = "febio-dev") -> str:
    """The form of the law one interface runs: "smooth" where the input names
    the smooth type or the run is built with contact="smooth", else FEBio's
    as the run asks for it ("febio-dev" or "febio-4.13")."""
    if record.type == SMOOTH_TYPE or contact == "smooth":
        return "smooth"
    if contact not in FEBIO_TIERS:
        raise ValueError(f"contact must be one of {TIERS}, got {contact!r}")
    return contact


def inspect_contact(record, model):
    """Coverage of one contact record: (status, note)."""
    if record.type not in TYPES:
        return NOT_SUPPORTED, ""
    smooth = record.type == SMOOTH_TYPE
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS + _NO_EFFECT]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    curves = curves_not_followed(record, ("kc",), model)
    if curves:
        return NOT_SUPPORTED, curves
    if smooth and float(record.get("w_tol", 0.0)) != 0.0:
        return NOT_SUPPORTED, (
            "w_tol: the smooth form of the law has no normal test; leave it out or set it to 0 "
            '(FEBio\'s form with the test is the type "contact potential")'
        )
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return NOT_SUPPORTED, model.mesh.surface_pair_problem(record.attrs.get("surface_pair"))
    for n in names:
        # A surface without a facet, which a part list of trusses alone
        # gives (model.Mesh.part_list_boundary). FEBio 4.13.0 stops reading
        # there: "Missing contact primary surface".
        if not model.mesh.surfaces[n].facets:
            return NOT_SUPPORTED, f"surface {n!r} has no facets"
    for n in names:
        if any(t not in _FACETS for t in model.mesh.surfaces[n].facet_types):
            return NOT_SUPPORTED, f"surface {n!r} has facets other than quad4 and tri3"
    if record.get("kc") is None:
        return NOT_SUPPORTED, "no kc"
    if int(float(record.get("check_intersections", 0))) != 0:
        return NOT_SUPPORTED, "check_intersections"
    note = "pairs found at every iterate; tangent in a matrix of its own"
    # `laugon` is a hidden integer parameter of FEContactPotential, which
    # has no Augment and no equations of its own (FEBio 4.13.0 and develop
    # a2a2bda): a number leaves the interface a penalty form (1, AUGLAG's
    # number, makes FEBio run one augmentation pass per time step, in which
    # the potential reports itself converged: the same run, cp_patch_laugon).
    # A word is an input error in FEBio ("invalid value"). PENALTY is read
    # here as 0 (deviations.md, row 5b); another word is refused with
    # FEBio's message (docs/design/contact_in_run.md, section 9d).
    laugon = str(record.get("laugon", "0")).strip()
    try:
        number = float(laugon)
    except ValueError:
        if laugon.upper() != "PENALTY":
            return NOT_SUPPORTED, f"laugon: invalid value: {laugon} (FEBio reads a number here and stops)"
        number = 0.0
    if number != 0.0:
        note += f"; laugon {laugon}: no effect, as in FEBio (the interface has no augmentation)"
    unused = [c.tag for c in record.children if c.tag in _NO_EFFECT]
    if unused:
        note += f"; {', '.join(unused)}: no effect, as in FEBio"
    if smooth:
        note = (
            FEBIO_WARP_ONLY + ". The smooth form of the contact potential: no normal test, pairs excluded by "
            "neighbors and by reference distance, weights of the reference configuration, contact points by facet "
            "size; " + note
        )
    elif float(record.get("w_tol", 0.0)) > 0.0 or float(record.get("R0_min", 0.0)) > 0.0:
        note += (
            "; with FEBio's form of the law, w_tol and R0_min decide which element pairs are active, as in FEBio "
            "(one passing point pair of the primary element activates the pair)"
        )
        if float(record.get("R0_min", 0.0)) > 0.0:
            note += '; with contact="febio-dev" R0_min also leaves out each point pair closer than it in the reference configuration'
    # A surface on a rigid body that the input moves: its points follow the
    # body and the force on them is not used. That runs, and no case
    # compares it with FEBio yet.
    moved = moving_rigid_nodes(model)
    if moved:
        on_surfaces = np.unique(np.concatenate([np.concatenate(model.mesh.surfaces[n].facets) for n in names]))
        for material, nodes in moved.items():
            if np.isin(on_surfaces, nodes).any():
                note += f"; a surface is on rigid body {material!r}, which the input moves: runs, not yet compared with FEBio"
    return IMPLEMENTED, note


@wp.kernel
def _zero_at(entries: wp.array(dtype=wp.int32), f: wp.array(dtype=wp.vec3d)):
    f[entries[wp.tid()]] = wp.vec3d()


@wp.kernel
def _add_into(f: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    out[i] = out[i] + f[i]


def add_force_off_rigid_nodes(term, force, out: wp.array) -> None:
    """out += f of a contact potential, with f computed by force(buffer).
    Where `term.rigid_node_entries` is set (the nodes of the rigid bodies
    with unknowns, analysis/steps.py), f is dropped on those entries before
    it is added: FEContactPotential::LoadVector and
    FEEdgeToSurfaceContactPotential::LoadVector assemble with
    FEGlobalVector::Assemble(lm, fe), which skips an entry whose equation
    number is negative, as that of a rigid node is, and so carries none of
    the force on a rigid node to its body, while their StiffnessMatrix
    assembles through FELinearSystem::Assemble with the nodes set, which
    carries the stiffness to it. Followed (FEBio develop a2a2bdac and
    4.13.0; `cp_strip_joined_block`)."""
    entries = getattr(term, "rigid_node_entries", None)
    if entries is None or len(entries) == 0:
        force(out)
        return
    own = getattr(term, "_force_buffer", None)
    if own is None or own.shape != out.shape:
        own = term._force_buffer = wp.zeros_like(out)
    else:
        own.zero_()
    force(own)
    wp.launch(_zero_at, dim=len(entries), inputs=[entries], outputs=[own], device=out.device)
    wp.launch(_add_into, dim=out.shape[0], inputs=[own], outputs=[out], device=out.device)


@wp.kernel
def _positions(X: wp.array(dtype=wp.vec3d), u: wp.array(dtype=wp.vec3d), x: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    x[i] = X[i] + u[i]


@wp.kernel
def _stiffness_table(
    kc: wp.array(dtype=wp.float64),  # (1,) the parameter, the value of the input
    factor: wp.float64,  # load curve value of kc
    per_kc: wp.array(dtype=wp.float64),  # (classes,) scale / R_out^p
    kcs: wp.array(dtype=wp.float64),
):
    """kcs = max(kc factor, 0) scale / R_out^p for each pair class: the
    stiffness the pair kernels read (contact/potential.py). FEBio does
    nothing at kc <= 0."""
    c = wp.tid()
    kcs[c] = wp.max(kc[0] * factor, wp.float64(0.0)) * per_kc[c]


@wp.kernel
def _mask_rows_and_columns(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    free: wp.array(dtype=wp.vec3d),
    vals: wp.array(dtype=wp.mat33d),
):
    k = wp.tid()
    vals[k] = wp.diag(free[rows[k]]) * vals[k] * wp.diag(free[cols[k]])


class ContactPotentialInRun(Term):
    """One `contact potential` or `smooth contact potential` interface of a
    model, as a Term.

    Args:
        record: The contact record of the input.
        model: The model it belongs to.
        fields: The field table of the system.
        device: The Warp device.
        tier: The form of the law, one of TIERS. When it is
            not given, the type of the record decides (`tier_of`).
    """

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"

    def __init__(self, record, model, fields, device, tier: str | None = None):
        if tier is None:
            tier = tier_of(record)
        if tier not in TIERS:
            raise ValueError(f"contact tier must be one of {TIERS}, got {tier!r}")
        self.name = record.name or record.attrs.get("surface_pair", "contact")
        self.tier = tier
        #: Whether a step in which a node moves farther than R_out in one
        #: iterate is rejected (`max_move`). A rule of this code, not of
        #: FEBio: on for the smooth form and off for FEBio's, where the line
        #: search decides the step as in FEBio. `build_system` turns it on
        #: for every interface with contact_step_limit="R_out".
        self.step_rule = tier == "smooth"
        self.device = device
        self.n = fields.count
        primary, secondary = _surface_pair(record, model)
        same = primary == secondary
        block = {c.tag: c.value for c in record.children if c.value is not None}
        r0_min_of_input = float(block.get("R0_min", 0.0))
        if tier == "smooth":
            r_out = float(block.get("R_out", 2.0))
            block["w_tol"] = 0.0
            block["exclude_neighbors"] = 1
            block["R0_min"] = max(float(block.get("R0_min", 0.0)), SMOOTH_EXCLUSION * r_out)
        # FEBio's form with `w_tol` or `R0_min` above zero: the two tests
        # decide which element pairs are active, by the normals of the
        # primary element, and every point pair of an active element pair is
        # summed, with "febio-dev" but those within R0_min
        # (contact/search.py, `flag_pairs_by_element`). Where one
        # surface is in contact with itself a point pair is then summed
        # once for each of its two ordered element pairs that is active,
        # which the search counts per pair; without the tests both are
        # always active and the factor 2 is a constant of the pair class.
        self.element_pairs = tier in FEBIO_TIERS and (float(block.get("w_tol", 0.0)) > 0.0 or r0_min_of_input > 0.0)
        params, kwargs, rule = from_febio_block(
            block,
            scale=2.0 if same and not self.element_pairs else 1.0,
            weight_mode=FEBIO_TIERS.get(tier, "reference"),
        )
        if tier == "smooth":
            kwargs["weight_mode"] = "reference"
            kwargs["skin"] = SMOOTH_SKIN * float(np.max(params.r_out))
        else:
            kwargs["skin"] = FEBIO_SKIN * float(np.max(params.r_out))
        self.r_out = float(np.max(params.r_out))
        # Contact points are addressed by entries of the field table: a point
        # moves with the `displacement` entries of its facet's nodes (for a
        # shell, its front face).
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        sets, triangles = [], []
        # For the outputs per facet: the facet of each point, numbered over
        # the surfaces in their order (the primary's facets first), and the
        # place of the point among the points of its facet in FEBio's order.
        point_facet, point_rank, first_facet = [], [], 0
        self.surface_names = [primary] if same else [primary, secondary]
        self.surface_facets = []
        self._scale = 2.0 if same else 1.0
        quad_option = dict(n_per_edge=rule["quad_n_per_edge"])
        quad_build = quad_facet_points
        if tier == "smooth" and SMOOTH_POINT_SPACING:
            quad_build = quad_facet_points_by_size
            quad_option["max_spacing"] = SMOOTH_POINT_SPACING * float(np.max(params.r_out))
        for body, name in enumerate([primary] if same else [primary, secondary]):
            surface = model.mesh.surfaces[name]
            for kind, build, option in (
                ("quad4", quad_build, quad_option),
                ("tri3", tri_facet_points, dict(order=rule["tri_order"])),
            ):
                facets = [entry[f] for f, t in zip(surface.facets, surface.facet_types) if t == kind]
                if facets:
                    facets = np.array(facets, dtype=np.int32)
                    sets.append(build(facets, X, body, **option))
                    of_kind = np.array([i for i, t in enumerate(surface.facet_types) if t == kind])
                    element = sets[-1].element
                    point_facet.append(first_facet + of_kind[element])
                    # The place of a point in its facet: the order the
                    # builder made them in ...
                    order = np.argsort(element, kind="stable")
                    rank = np.empty(len(element), dtype=np.int32)
                    counts = np.bincount(element, minlength=len(facets))
                    rank[order] = np.arange(len(element)) - np.repeat(np.cumsum(counts) - counts, counts)
                    # ... and from it FEBio's, for a rule of FEBio's.
                    if build is not quad_facet_points_by_size:
                        rank = FEBIO_POINT_ORDER[kind, int(counts.max())][rank]
                    point_rank.append(rank)
                    # For the intersection check: each quad as two triangles.
                    triangles.append(facets[:, :3])
                    if kind == "quad4":
                        triangles.append(facets[:, [0, 2, 3]])
            self.surface_facets.append((first_facet, len(surface.facets)))
            first_facet += len(surface.facets)
        points = ContactPoints.concatenate(sets) if len(sets) > 1 else sets[0]
        self._point_facet = np.concatenate(point_facet).astype(np.int32)
        point_rank = np.concatenate(point_rank)
        facet_points = np.full((first_facet, int(point_rank.max()) + 1), -1, dtype=np.int32)
        facet_points[self._point_facet, point_rank] = np.arange(points.count)
        self._facet_point_count = np.bincount(self._point_facet, minlength=first_facet)
        self._gap_tables = [
            wp.array(a, dtype=wp.int32, device=device) for a in (self._point_facet, point_rank, facet_points)
        ]
        self._gap_grid = None
        # One class of pairs. Two surfaces interact with each other only; one
        # surface named twice interacts with itself.
        pair_class = np.array([[0]]) if same else np.array([[-1, 0], [0, -1]])
        # FEBio applies R0_min to every pair, also between the two surfaces.
        # The reference-distance exclusion the smooth tier adds is for
        # self-contact: between two surfaces it applies only where they are
        # one mesh (they share nodes, as when an input names one set of
        # facets twice). Two separate bodies may start close and must still
        # be able to meet.
        if not same:
            first, second = (
                set(np.unique(np.concatenate(model.mesh.surfaces[n].facets))) for n in (primary, secondary)
            )
            self.surfaces_share_nodes = bool(first & second)
            kwargs["r_cross"] = params.r_self if self.surfaces_share_nodes else r0_min_of_input
        else:
            self.surfaces_share_nodes = True
        if self.element_pairs:
            kwargs["element_gate"] = (self._point_facet, facet_points, r0_min_of_input, 0)
            kwargs["gate_points"] = tier == "febio-dev"
        self.potential = ContactPotential(points, params, pair_class, X, self.n, device=device, **kwargs)
        # kc, the parameter, and its load curve. The potential holds
        # kcs = scale kc / R_out^p per pair class; `update` writes it.
        kc = record.child("kc")
        lc = kc.attrs.get("lc")
        self.model = model
        self.load_controller = int(lc) if lc else None
        self.kc = wp.array([float(kc.value)], dtype=wp.float64, device=device, requires_grad=True)
        self.kc_factor = 1.0
        self._per_kc = wp.array(params.scale / params.r_out**params.p, dtype=wp.float64, device=device)
        self.X = wp.array(X, dtype=wp.vec3d, device=device)
        # With a gradient, so that a tape over `update` and `residual` carries
        # the dependence of the contact force on the displacements
        # (assembly/coloring.py, tangent_by_tape).
        self.x = wp.zeros(self.n, dtype=wp.vec3d, device=device, requires_grad=True)
        #: Pairs in the list. With a margin on the list (the smooth tier)
        #: some are beyond R_out; `pairs` counts those within.
        self.intersections = FacetIntersections(np.concatenate(triangles), device) if COUNT_INTERSECTIONS else None
        self.candidates = 0
        self._pairs = 0
        self._K = None
        self._K_unmasked = None

    def pairs_in_reference_state(self) -> int:
        """Pairs that act in the undeformed configuration. Zero unless the
        surfaces start within R_out of each other, or a pair that should
        have been left out is not; `build_system` reports a count above
        zero, since either is worth knowing before a run."""
        self.select(self.X)
        count = self.pairs
        self.potential.search.invalidate()
        self.candidates, self._pairs = 0, 0
        return count

    @property
    def pairs(self) -> int:
        """Pairs within R_out at the last `update` (FEBio: the active pairs)."""
        if self._pairs is None:
            self._pairs = self.potential.active_pairs() if self.candidates else 0
        return self._pairs

    def select(self, x: wp.array) -> None:
        """The pair search for positions `x`."""
        self.candidates = self.potential.build_pairs(x)
        # With a margin, or with FEBio's element-pair rule, the list holds
        # pairs that do not act: those that do are counted when asked for.
        listed_only = self.potential.search.skin > 0.0 or self.element_pairs
        self._pairs = None if listed_only else self.candidates

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """The stiffness at this time, current positions, then the pair
        search (FEContactPotential::Update)."""
        if self.load_controller is not None:
            self.kc_factor = float(self.model.load_controller(self.load_controller).value(state.time))
        wp.launch(
            _stiffness_table,
            dim=len(self._per_kc),
            inputs=[self.kc, self.kc_factor, self._per_kc],
            outputs=[self.potential.tables[0]],
            device=self.device,
        )
        wp.launch(_positions, dim=self.n, inputs=[self.X, state.u], outputs=[self.x], device=self.device)
        self.select(self.x)
        return OK

    def residual(self, state: State, history, out: wp.array) -> None:
        """out += f, the repulsive nodal forces -dE_c/dx: an external force
        (none on the nodes of a rigid body with unknowns, as in FEBio:
        `add_force_off_rigid_nodes`)."""
        add_force_off_rigid_nodes(self, lambda f: self.potential.energy_force(self.x, f), out)

    def linearize(self, state: State, history, exact: bool = False):
        return None  # see contact_matrix

    def parameters(self) -> dict:
        return {"kc": self.kc}

    # -- beyond Term ---------------------------------------------------------

    #: The largest move of a node in one iterate that the interface accepts,
    #: or None where it has no such limit (`step_rule`). Beyond R_out a point
    #: can pass through a surface unseen (contact note).
    @property
    def max_move(self) -> float | None:
        return self.r_out if self.step_rule else None

    def contact_matrix(self, free: wp.array):
        """K_c = d2E_c/dx2 over the current pairs as a block matrix with the
        constrained rows and columns zeroed, or None without pairs. Call
        after `update`."""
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

    def surface_data(self, state: State | None = None) -> dict:
        """FEBio's surface outputs of the interface at the last `update`:
        {surface name: {"contact gap": (facets,), "contact pressure":
        (facets,), "contact area": number}}.

        The gap and the pressure of a facet are the mean over its contact
        points of the point values, as FEPlotContactGap and
        FEPlotContactPressure average over the integration points
        (writeAverageElementValue); the point values are FEBio's
        (contact/gap.py). The area is FEContactPotentialSurface::
        GetContactArea: the current area of the points of the surface whose
        traction is not zero. A secondary surface that is not the primary
        has pressure and area and a gap of zero, as in FEBio, which sets
        the gap on the primary only.

        Args:
            state: Not read. It is in the signature every contact term
                shares (`sliding-elastic` evaluates at it); here the values
                are those of the last `update`, which in a run is the
                converged state the outputs are collected at.
        """
        s = self.potential.search
        n = s.n_pts
        dev = dict(device=self.device)
        # Points, normals and current weights of the state, and the forces
        # of its pairs.
        scratch = wp.zeros(self.n, dtype=wp.vec3d, **dev)
        if self.candidates:
            self.potential.energy_force(self.x, scratch)
        else:
            self.potential.f_pts.zero_()
        s.update_points(self.x)
        gap = wp.zeros(n, dtype=wp.float64, **dev)
        pressure = wp.zeros(n, dtype=wp.float64, **dev)
        if self._gap_grid is None:
            self._gap_grid = wp.HashGrid(64, 64, 64, device=self.device, dtype=wp.float64)
        self._gap_grid.build(s.pts, self.r_out)
        wp.launch(
            febio_point_gap,
            dim=n,
            inputs=[
                self._gap_grid.id, s.pts, s.normals, s.ref_pts, s.body, s.element, s.pt_nodes, s.pair_class,
                s.r_out, s.w_tol, s.r_self, s.r_cross, s.exclusion, self.r_out, *self._gap_tables, 0,
            ],
            outputs=[gap],
            device=self.device,
        )  # fmt: skip
        # FEBio's traction m_tc is per unit current area under either of its
        # laws: through 4.13.0 the force of a point is its current weight
        # times the traction, and since 95d1998a FEBio scales the traction
        # by m_J0 / m_Jt so that it stays so (ElementForce). Both are the
        # force over the current weight. The smooth form keeps its own rule,
        # the force over the weight of the law (reference).
        per_area = s.cur_weight if self.tier in FEBIO_TIERS else self.potential.point_weights()
        wp.launch(
            point_pressure,
            dim=n,
            inputs=[self.potential.f_pts, per_area, self._scale],
            outputs=[pressure],
            device=self.device,
        )
        traction = wp.zeros(n, dtype=wp.vec3d, **dev)
        wp.launch(
            point_traction,
            dim=n,
            inputs=[self.potential.f_pts, per_area, self._scale],
            outputs=[traction],
            device=self.device,
        )
        gap, pressure, area = gap.numpy(), pressure.numpy(), s.cur_weight.numpy()
        traction = traction.numpy()
        total = len(self._facet_point_count)
        per_facet = lambda a: np.bincount(self._point_facet, weights=a, minlength=total) / self._facet_point_count
        gap, pressure_facet = per_facet(gap), per_facet(pressure)
        # FEPlotContactTraction: FEContactPotentialSurface::GetContactTraction,
        # the mean of m_tc over the points of the facet.
        traction_facet = np.stack([per_facet(traction[:, c]) for c in range(3)], axis=1)
        out = {}
        for body, (name, (start, count)) in enumerate(zip(self.surface_names, self.surface_facets)):
            mine = self.potential.points.body == body
            out[name] = {
                "contact gap": gap[start : start + count],
                "contact pressure": pressure_facet[start : start + count],
                "contact traction": traction_facet[start : start + count],
                "contact area": float(area[mine & (pressure > 0.0)].sum()),
            }
        return out

    def results(self) -> dict:
        """Outputs at the last residual. "reference contact area" is the
        area of the integration points with a nonzero traction (the rule of
        Wu et al. 2022), summed over both surfaces from the reference areas
        of the points. It is not FEBio's "contact area", which sums current
        areas per surface (FEContactPotentialSurface::GetContactArea); that
        value is in `surface_data`, and is the one written to a file. Either is
        a sum of step functions of the state, so it is an output and not
        an objective: its gradient is zero almost everywhere."""
        out = {
            "reference contact area": self.potential.contact_area() if self.pairs else 0.0,
            "pairs": self.pairs,
            "energy": self.potential.energy_value() if self.pairs else 0.0,
        }
        if self.intersections is not None:
            # Facet pairs of the interface that cut through each other at
            # this state: zero in a sound solution.
            out["intersecting facet pairs"] = self.intersections.count(self.x)
        return out
