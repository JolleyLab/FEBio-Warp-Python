"""Candidate pair generation for point-based contact.

Selection, not physics: which pairs of contact points can interact in the
current configuration. The result is an explicit pair list that the energy,
force and tangent kernels loop over. Keeping selection separate from
evaluation is what makes the evaluation differentiable (the pair set is
piecewise constant in the nodal positions) and what lets the whole Newton body
run without host synchronization.

Mechanics of the search (Kamensky 2018, Section 3.1; FEBio's uniform grid
through a2a2bdac, whose cell size is at least R_out; FEBio's own since f1a2b86
is a hierarchy of bounding volumes):

* ``wp.HashGrid`` in float64 on the points themselves, cell size equal to the
  search radius.
* Two passes, count then fill, with a device-side exclusive scan in between, so
  the pair buffer has fixed capacity and overflow is detected by a single
  host read at a convenient time.
* A pair (i, j) with i < j is kept when its effective distance
  ``|x_j - x_i| - radius_i - radius_j`` is below the outer radius of its pair
  class and it is not excluded.

Exclusion (self-contact):

* reference distance below ``r_self`` within a body, or below ``r_cross``
  between two bodies: excluded (FEBio ``R0_min``, which FEBio applies to
  every pair);
* source elements that share nodes, whichever body each belongs to (two
  surfaces can be two names for one set of facets), depending on ``exclusion``: ``"element"`` drops points of the
  same source element (FEBio with ``exclude_neighbors`` set to 0: only an
  element against itself is skipped, neighbors are left to ``w_tol`` and
  ``R0_min``); ``"neighbors"`` drops points whose source elements share a
  node (FEBio's default, ``exclude_neighbors`` 1); ``"none"`` applies the
  reference distance only.
  Element ids are per builder call, so give each builder call its own body
  when using ``"element"``.

``w_tol``: a pair is dropped when the cosine between the pair direction and
the current facet normal is below ``w_tol``. Two deliberate differences from
FEBio's FEContactPotential in this selection: FEBio
applies ``w_tol`` and ``R0_min`` as element-pair activation gates (one passing
Gauss-point pair activates the whole element pair, which is then summed
without rechecking) and tests only the primary point's normal; here both are
applied per point pair, and a pair is dropped only when every point of the
pair that has a normal fails the test. FEBio's rule is available as well:
with ``element_gate`` (the facet of every point and the points of every
facet) the selection lists every pair in range that topology does not
exclude, and ``flag_pairs_by_element`` writes to ``pair_on`` how often FEBio
sums each. A run with FEBio's form of the law uses it (contact/in_run.py). FEBio's edge-to-surface variant
declares ``w_tol`` but does not use it; here a wire-to-surface pair is tested
through the surface point's normal. With ``w_tol > 0`` the energy is not
continuous in the positions (a pair in range can be switched by the normal
test); with ``w_tol = 0`` it is C2.

A margin on the list (``skin``). With ``skin`` above zero the list holds every
pair within the outer radius plus ``skin``, and is kept, not rebuilt, as long
as no point has moved farther than half of ``skin`` since it was built: no
pair can then have come within the outer radius without being in the list (a
neighbor list with a margin, as in molecular dynamics: Verlet, Phys Rev 159,
98-103, 1967, doi:10.1103/PhysRev.159.98). The
pairs beyond the outer radius contribute nothing to the energy, the force or
the tangent, so the result is the one without a margin. What it buys is a
pair list, and with it a sparsity pattern of the contact tangent, that stays
the same over many iterates, so that a direct solver need not analyse a new
pattern at each of them. The list must not depend on the state. With
``w_tol`` above zero and a margin, the normal test is therefore taken out of
the selection and applied when the pairs are evaluated: `build` writes one
flag per pair of the list (``pair_on``: within the outer radius and passing
the normal test at the current normals), and the pair kernels skip the pairs
whose flag is zero. The pairs that act are those a list without a margin
would hold; the order of summation differs, so results agree to round-off.

Not yet implemented from FEBio: ``check_intersections`` (cutting the step on
a facet crossing; contact/intersections.py counts the crossings).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .points import ContactPoints

f64 = wp.float64
vec3d = wp.vec3d


@wp.kernel
def interpolate_points(
    node_x: wp.array(dtype=vec3d),
    pt_nodes: wp.array2d(dtype=int),
    pt_w: wp.array2d(dtype=f64),
    pts: wp.array(dtype=vec3d),
):
    i = wp.tid()
    x = vec3d()
    for a in range(pt_nodes.shape[1]):
        n = pt_nodes[i, a]
        if n >= 0:
            x = x + pt_w[i, a] * node_x[n]
    pts[i] = x


@wp.kernel
def point_frames(
    node_x: wp.array(dtype=vec3d),
    pt_nodes: wp.array2d(dtype=int),
    pt_w: wp.array2d(dtype=f64),
    pt_dw1: wp.array2d(dtype=f64),
    pt_dw2: wp.array2d(dtype=f64),
    rule_w: wp.array(dtype=f64),
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    cur_weight: wp.array(dtype=f64),
):
    """Position, current unit normal (zero for lines and bare nodes) and current
    Jacobian-weighted integration weight of each point, as FEBio's
    FEContactPotential::UpdateSurface computes them."""
    i = wp.tid()
    x = vec3d()
    t1 = vec3d()
    t2 = vec3d()
    for a in range(pt_nodes.shape[1]):
        n = pt_nodes[i, a]
        if n >= 0:
            xn = node_x[n]
            x = x + pt_w[i, a] * xn
            t1 = t1 + pt_dw1[i, a] * xn
            t2 = t2 + pt_dw2[i, a] * xn
    pts[i] = x
    l1 = wp.length(t1)
    l2 = wp.length(t2)
    if l2 > f64(0.0):
        nrm = wp.cross(t1, t2)
        J = wp.length(nrm)
        if J > f64(0.0):
            normals[i] = nrm / J
        else:  # degenerate facet: no usable normal, zero current weight
            normals[i] = vec3d()
        cur_weight[i] = rule_w[i] * J
    elif l1 > f64(0.0):
        normals[i] = vec3d()
        cur_weight[i] = rule_w[i] * l1
    else:
        normals[i] = vec3d()
        cur_weight[i] = rule_w[i]


@wp.kernel
def scatter_to_nodes(
    f_pts: wp.array(dtype=vec3d),
    pt_nodes: wp.array2d(dtype=int),
    pt_w: wp.array2d(dtype=f64),
    f_nodes: wp.array(dtype=vec3d),
):
    """Transpose of interpolate_points: accumulate point vectors onto nodes."""
    i = wp.tid()
    for a in range(pt_nodes.shape[1]):
        n = pt_nodes[i, a]
        if n >= 0:
            wp.atomic_add(f_nodes, n, pt_w[i, a] * f_pts[i])


@wp.func
def pair_excluded(
    i: int,
    j: int,
    body: wp.array(dtype=int),
    element: wp.array(dtype=int),
    ref_pts: wp.array(dtype=vec3d),
    r_self: f64,
    r_cross: f64,
    pt_nodes: wp.array2d(dtype=int),
    exclusion: int,
) -> bool:
    """exclusion: 0 none, 1 same source element, 2 source elements sharing a node.

    As FEContactPotential (BuildNeighborTable, Update): an element pair is
    left out by the nodes its two elements share, whichever of the two
    surfaces each is listed under, and by the reference distance of its
    points. Two surfaces that are two names for one set of facets (some
    inputs write self-contact so) are therefore treated as self-contact.
    The reference distance is `r_self` within a body and `r_cross` between
    two bodies.
    """
    same_body = body[i] == body[j]
    limit = r_cross
    if same_body:
        limit = r_self
    if wp.length(ref_pts[j] - ref_pts[i]) < limit:
        return True
    if exclusion == 0:
        return False
    if exclusion == 1 and same_body:
        return element[i] == element[j]
    # Nodes the two source elements share. Between two bodies the element
    # numbers are not comparable, so "the same element" is read from the
    # nodes: every node of one is a node of the other.
    shared = int(0)
    count = int(0)
    for a in range(pt_nodes.shape[1]):
        na = pt_nodes[i, a]
        if na >= 0:
            count += 1
            for b in range(pt_nodes.shape[1]):
                if pt_nodes[j, b] == na:
                    shared += 1
    if exclusion == 2:
        return shared > 0
    return shared == count


@wp.func
def pair_active(
    i: int,
    j: int,
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    radius: wp.array(dtype=f64),
    body: wp.array(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    margin: f64,
) -> bool:
    """Whether two points are now within r_out + margin, radii taken off, and
    pass |e . n| >= w_tol at one of them at least (two points without a normal
    pass). FEContactPotential::Update tests the normal of the primary point
    only (module docstring, ``w_tol``)."""
    c = pair_class[body[i], body[j]]
    if c < 0:
        return False
    d = pts[j] - pts[i]
    dist = wp.length(d)
    if dist <= f64(0.0):  # coincident points have no direction; never pair them
        return False
    if dist - radius[i] - radius[j] >= r_out[c] + margin:
        return False
    if w_tol > f64(0.0):
        e = d / dist
        ni = normals[i]
        nj = normals[j]
        has_i = wp.length_sq(ni) > f64(0.0)
        has_j = wp.length_sq(nj) > f64(0.0)
        pass_i = has_i and (wp.abs(wp.dot(e, ni)) >= w_tol)
        pass_j = has_j and (wp.abs(wp.dot(e, nj)) >= w_tol)
        if (has_i or has_j) and not (pass_i or pass_j):
            return False
    return True


@wp.kernel
def count_pairs(
    grid: wp.uint64,
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    ref_pts: wp.array(dtype=vec3d),
    radius: wp.array(dtype=f64),
    body: wp.array(dtype=int),
    element: wp.array(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    pt_nodes: wp.array2d(dtype=int),
    exclusion: int,
    search_radius: f64,
    r_self: f64,
    r_cross: f64,
    margin: f64,
    counts: wp.array(dtype=int),
):
    """The first pass of the search: how many points j > i each point i is
    paired with, by `pair_active` and `pair_excluded`. `fill_pairs` makes the
    same tests, so its places are the scan of these counts."""
    i = wp.tid()
    n = int(0)
    q = wp.hash_grid_query(grid, pts[i], search_radius)
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        if j > i:
            if pair_active(i, j, pts, normals, radius, body, pair_class, r_out, w_tol, margin):
                if not pair_excluded(i, j, body, element, ref_pts, r_self, r_cross, pt_nodes, exclusion):
                    n += 1
    counts[i] = n


@wp.kernel
def fill_pairs(
    grid: wp.uint64,
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    ref_pts: wp.array(dtype=vec3d),
    radius: wp.array(dtype=f64),
    body: wp.array(dtype=int),
    element: wp.array(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    pt_nodes: wp.array2d(dtype=int),
    exclusion: int,
    search_radius: f64,
    r_self: f64,
    r_cross: f64,
    margin: f64,
    offsets: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
):
    """The second pass of the search: the pairs (i, j), i < j, that
    `count_pairs` counted, written from offsets[i] on. Pairs beyond the
    capacity of `pairs` are left out; `check_overflow` finds that."""
    i = wp.tid()
    k = offsets[i]
    cap = pairs.shape[0]
    q = wp.hash_grid_query(grid, pts[i], search_radius)
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        if j > i:
            if pair_active(i, j, pts, normals, radius, body, pair_class, r_out, w_tol, margin):
                if not pair_excluded(i, j, body, element, ref_pts, r_self, r_cross, pt_nodes, exclusion):
                    if k < cap:
                        pairs[k] = wp.vec2i(i, j)
                    k += 1


@wp.kernel
def total_from_scan(
    counts: wp.array(dtype=int),
    offsets: wp.array(dtype=int),
    n_pairs: wp.array(dtype=int),
):
    last = counts.shape[0] - 1
    n_pairs[0] = offsets[last] + counts[last]


@wp.kernel
def flag_pairs(
    pairs: wp.array(dtype=wp.vec2i),
    n_pairs: wp.array(dtype=int),
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    radius: wp.array(dtype=f64),
    body: wp.array(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    pair_on: wp.array(dtype=int),
):
    """pair_on[k] = 1 where pair k of the list is within the outer radius and
    passes the normal test now (the test `pair_active` makes in a selection
    without a margin), else 0."""
    k = wp.tid()
    if k >= n_pairs[0]:
        return
    if pair_active(pairs[k][0], pairs[k][1], pts, normals, radius, body, pair_class, r_out, w_tol, f64(0.0)):
        pair_on[k] = 1
    else:
        pair_on[k] = 0


@wp.func
def element_reaches(
    a: int,
    b: int,
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    ref_pts: wp.array(dtype=vec3d),
    facet: wp.array(dtype=int),
    facet_points: wp.array2d(dtype=int),
    r_out: f64,
    w_tol: f64,
    r0_min: f64,
) -> int:
    """1 if the element of point b is an active element of the element of
    point a by FEBio's rule, else 0.

    FEContactPotential::Update: element e2 becomes an active element of the
    primary element e1 when one integration point n of e1 and one m of e2
    have

        |x_n - x_m| < R_out,  |e . n_n| >= w_tol,  |X_n - X_m| >= R0_min

    with e the unit vector between the two points and n_n the current normal
    at the point of e1. The test is on the normal of e1 alone, so it is not
    symmetric in the two elements. (FEBio stops at the first pair that
    passes and takes the points in an order; the set of active elements
    does not depend on that order, only the `contact gap` does:
    contact/gap.py.)"""
    e1 = facet[a]
    e2 = facet[b]
    for q in range(facet_points.shape[1]):
        n = facet_points[e1, q]
        if n >= 0:
            for r in range(facet_points.shape[1]):
                m = facet_points[e2, r]
                if m >= 0:
                    d = pts[n] - pts[m]
                    dist = wp.length(d)
                    if dist < r_out and dist > f64(0.0):
                        if wp.abs(wp.dot(d / dist, normals[n])) >= w_tol:
                            if wp.length(ref_pts[n] - ref_pts[m]) >= r0_min:
                                return 1
    return 0


@wp.kernel
def flag_pairs_by_element(
    pairs: wp.array(dtype=wp.vec2i),
    n_pairs: wp.array(dtype=int),
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    ref_pts: wp.array(dtype=vec3d),
    body: wp.array(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    r0_min: f64,
    facet: wp.array(dtype=int),
    facet_points: wp.array2d(dtype=int),
    primary_body: int,
    point_r0_min: f64,
    pair_on: wp.array(dtype=int),
):
    """pair_on[k] = the number of times FEBio sums the point pair k: once for
    each ordered pair of its two elements that is active (`element_reaches`),
    the first of them an element of the primary surface.

    FEContactPotential::LoadVector and StiffnessMatrix go over the elements
    of the primary surface and, for each, over its active elements, and sum
    every point pair of the two elements within R_out (ElementForce,
    ElementStiffness). In FEBio 4.13.0 a point pair has no test of its own;
    FEBio develop since f1a2b86 skips one closer than R0_min in the
    reference configuration, which is `point_r0_min` above zero here.
    Between two surfaces a point pair is
    therefore summed once or not at all. Where one surface is both primary
    and secondary, element e1 may have e2 active, e2 may have e1 active, or
    both, each by the normals of its own points: the pair is summed 0, 1 or
    2 times."""
    k = wp.tid()
    if k >= n_pairs[0]:
        return
    i = pairs[k][0]
    j = pairs[k][1]
    c = pair_class[body[i], body[j]]
    on = int(0)
    if point_r0_min > f64(0.0) and wp.length(ref_pts[i] - ref_pts[j]) < point_r0_min:
        c = -1
    if c >= 0:
        if body[i] == primary_body:
            on += element_reaches(i, j, pts, normals, ref_pts, facet, facet_points, r_out[c], w_tol, r0_min)
        if body[j] == primary_body:
            on += element_reaches(j, i, pts, normals, ref_pts, facet, facet_points, r_out[c], w_tol, r0_min)
    pair_on[k] = on


@wp.kernel
def largest_point_move(pts: wp.array(dtype=vec3d), pts0: wp.array(dtype=vec3d), largest: wp.array(dtype=f64)):
    """largest[0] = max over points of |pts - pts0|^2."""
    i = wp.tid()
    wp.atomic_max(largest, 0, wp.length_sq(pts[i] - pts0[i]))


class PairSearch:
    """Device-resident contact points and their current pair list.

    ``points`` defines the point set; ``pair_class`` is a symmetric
    [n_bodies, n_bodies] integer table (-1 means the two bodies never
    interact); ``r_out`` holds the outer radius of each class. ``ref_node_x``
    is the reference configuration used for the reference-distance exclusion.
    ``exclusion`` is ``"element"``, ``"neighbors"`` or ``"none"`` (module
    notes). ``grid_dim`` is the hash grid resolution per axis and
    ``pairs_per_point`` the initial pair-buffer capacity per point; both are
    performance tunables, and the buffer grows on overflow. ``skin`` is the
    margin of the list (module notes); zero rebuilds the list at every call.
    """

    EXCLUSION_MODES = {"none": 0, "element": 1, "neighbors": 2}

    def __init__(
        self,
        points: ContactPoints,
        pair_class: np.ndarray,
        r_out: np.ndarray,
        ref_node_x: np.ndarray,
        r_self: float,
        exclusion: str = "neighbors",
        w_tol: float = 0.0,
        device: str = "cpu",
        grid_dim: int = 64,
        pairs_per_point: int = 48,
        skin: float = 0.0,
        r_cross: float = 0.0,
        element_gate: tuple | None = None,
        gate_points: bool = False,
    ):
        self.points = points
        self.device = device
        self.n_pts = points.count
        if exclusion not in self.EXCLUSION_MODES:
            raise ValueError("exclusion must be 'none', 'element' or 'neighbors'")
        self.exclusion = self.EXCLUSION_MODES[exclusion]
        self.r_self = float(r_self)
        #: Reference-distance exclusion between two bodies (FEBio applies
        #: R0_min to every pair; the default here, zero, excludes nothing).
        self.r_cross = float(r_cross)
        self.w_tol = float(w_tol)
        self.skin = float(skin)
        if self.skin < 0.0:
            raise ValueError("skin must not be negative")
        #: With a margin and the normal test, the test moves from the
        #: selection to the evaluation (module notes).
        self.gate_at_evaluation = self.skin > 0.0 and self.w_tol > 0.0
        #: FEBio's rule for `w_tol` and `R0_min`: they decide which element
        #: pairs are active, and every point pair of an active element pair
        #: is summed (`flag_pairs_by_element`). Given as (facet of each
        #: point, points of each facet with -1 beyond, R0_min, body of the
        #: primary surface). The list then holds every point pair within
        #: the outer radius that topology does not exclude, and `pair_on`
        #: says how often each is summed. Without it the two tests are made
        #: per point pair (module notes).
        self.element_gate = element_gate is not None
        #: With `element_gate`: whether R0_min is a test of each point pair
        #: of an active element pair as well (`flag_pairs_by_element`).
        self.gate_points = bool(gate_points)
        if self.element_gate:
            point_facet, facet_points, r0_min, primary_body = element_gate
            self.point_facet = wp.array(np.asarray(point_facet, dtype=np.int32), dtype=int, device=device)
            self.facet_points = wp.array(np.asarray(facet_points, dtype=np.int32), dtype=int, device=device)
            self.gate_r0_min = float(r0_min)
            self.primary_body = int(primary_body)
            if np.any(np.asarray(points.radius) != 0.0):
                raise ValueError("the element-pair rule is for surface points (radius 0)")
        pair_class = np.asarray(pair_class, dtype=np.int32)
        r_out = np.asarray(r_out, dtype=np.float64)
        if pair_class.ndim != 2 or pair_class.shape[0] != pair_class.shape[1]:
            raise ValueError("pair_class must be a square [n_bodies, n_bodies] table")
        if not np.array_equal(pair_class, pair_class.T):
            raise ValueError("pair_class must be symmetric: pairs are stored unordered")
        if points.body.max() >= pair_class.shape[0]:
            raise ValueError("a body id exceeds the pair_class table")
        if pair_class.max() >= r_out.shape[0]:
            raise ValueError("a pair class exceeds the parameter table")

        self.pt_nodes = wp.array(points.pt_nodes, dtype=int, device=device)
        self.pt_w = wp.array(points.pt_w, dtype=f64, device=device)
        self.pt_dw1 = wp.array(points.pt_dw1, dtype=f64, device=device)
        self.pt_dw2 = wp.array(points.pt_dw2, dtype=f64, device=device)
        self.rule_w = wp.array(points.rule_weight, dtype=f64, device=device)
        self.radius = wp.array(points.radius, dtype=f64, device=device)
        self.body = wp.array(points.body, dtype=int, device=device)
        self.element = wp.array(points.element, dtype=int, device=device)
        self.pair_class = wp.array(pair_class, dtype=int, device=device)
        self.r_out = wp.array(r_out, dtype=f64, device=device)

        # pts carries a gradient buffer so the energy can be recorded on a tape
        self.pts = wp.zeros(self.n_pts, dtype=vec3d, device=device, requires_grad=True)
        self.normals = wp.zeros(self.n_pts, dtype=vec3d, device=device)
        self.cur_weight = wp.zeros(self.n_pts, dtype=f64, device=device)
        self.counts = wp.zeros(self.n_pts, dtype=int, device=device)
        self.offsets = wp.zeros(self.n_pts, dtype=int, device=device)
        self.n_pairs_dev = wp.zeros(1, dtype=int, device=device)
        self.capacity = int(pairs_per_point * self.n_pts)
        self.pairs = wp.zeros(self.capacity, dtype=wp.vec2i, device=device)
        self.pair_on = wp.ones(self.capacity, dtype=int, device=device)
        self.grid = wp.HashGrid(grid_dim, grid_dim, grid_dim, device=device, dtype=f64)
        # every pair whose effective distance can be below r_out must be in reach
        self.search_radius = float(r_out.max() + 2.0 * points.radius.max() + self.skin)
        self.n_pairs = 0
        #: True when `n_pairs` on the host is the count of the list on the device.
        self.count_known = True
        #: Points at which the list in hand was built (skin > 0), and how
        #: often a list was built and kept, for measurements.
        self._built_at = None
        self._moved = wp.zeros(1, dtype=f64, device=device)
        self.builds = 0
        self.reuses = 0

        ref_x = wp.array(np.asarray(ref_node_x, dtype=np.float64), dtype=vec3d, device=device)
        self.ref_pts = wp.zeros(self.n_pts, dtype=vec3d, device=device)
        wp.launch(
            interpolate_points,
            dim=self.n_pts,
            inputs=[ref_x, self.pt_nodes, self.pt_w],
            outputs=[self.ref_pts],
            device=device,
        )

    def update_points(self, node_x: wp.array):
        """Positions, current normals and current weights for ``node_x``."""
        wp.launch(
            point_frames,
            dim=self.n_pts,
            inputs=[
                node_x,
                self.pt_nodes,
                self.pt_w,
                self.pt_dw1,
                self.pt_dw2,
                self.rule_w,
            ],
            outputs=[self.pts, self.normals, self.cur_weight],
            device=self.device,
        )

    def _selection_args(self):
        return [
            self.grid.id,
            self.pts,
            self.normals,
            self.ref_pts,
            self.radius,
            self.body,
            self.element,
            self.pair_class,
            self.r_out,
            f64(0.0 if (self.gate_at_evaluation or self.element_gate) else self.w_tol),
            self.pt_nodes,
            self.exclusion,
            f64(self.search_radius),
            # With the element-pair rule the reference distance is part of
            # the activation of an element pair, not a test of a point pair.
            f64(0.0 if self.element_gate else self.r_self),
            f64(0.0 if self.element_gate else self.r_cross),
            f64(self.skin),
        ]

    def launch_dim(self) -> int:
        """How many pairs a kernel over the list has to visit: the count when
        the host knows it, the whole buffer otherwise (the kernels return
        early beyond the count on the device)."""
        return max(self.n_pairs, 1) if self.count_known else self.capacity

    def invalidate(self) -> None:
        """Forget the list in hand, so that the next `build` searches."""
        self._built_at = None

    def _list_still_valid(self) -> bool:
        if self.skin <= 0.0 or self._built_at is None:
            return False
        self._moved.zero_()
        wp.launch(
            largest_point_move,
            dim=self.n_pts,
            inputs=[self.pts, self._built_at],
            outputs=[self._moved],
            device=self.device,
        )
        return float(self._moved.numpy()[0]) < (0.5 * self.skin) ** 2

    def build(self, node_x: wp.array, sync: bool = True) -> int:
        """Enumerate the pairs of configuration ``node_x``.

        With ``sync=True`` the pair count is read back and the buffer regrown
        and refilled on overflow. With ``sync=False`` nothing touches the host;
        call ``check_overflow`` later (once per step is enough) and rebuild if
        it returns True, since an overflowed list is incomplete.
        """
        self.update_points(node_x)
        if sync and self._list_still_valid():
            self.reuses += 1
            self._flag_pairs()
            return self.n_pairs
        self._built_at = None
        self.builds += 1
        self.grid.build(self.pts, self.search_radius)
        sel = self._selection_args()
        # The two kernels that enumerate the pairs are kept off a tape: their
        # outputs are integers, so their adjoint is zero, and it would sum
        # into the adjoint of the points once per neighbor met in the hash
        # grid, a number Warp's deterministic mode cannot bound, so the mode
        # refuses that backward pass (docs/design/linear_solve.md,
        # "Repeatability from run to run").
        wp.launch(
            count_pairs,
            dim=self.n_pts,
            inputs=sel,
            outputs=[self.counts],
            device=self.device,
            record_tape=False,
        )
        wp.utils.array_scan(self.counts, self.offsets, inclusive=False)
        wp.launch(
            total_from_scan,
            dim=1,
            inputs=[self.counts, self.offsets],
            outputs=[self.n_pairs_dev],
            device=self.device,
        )
        wp.launch(
            fill_pairs,
            dim=self.n_pts,
            inputs=sel + [self.offsets],
            outputs=[self.pairs],
            device=self.device,
            record_tape=False,
        )
        self.count_known = False
        if sync:
            if self.check_overflow():
                return self.build(node_x, sync=True)
            if self.skin > 0.0:
                self._built_at = wp.clone(self.pts)
        self._flag_pairs()
        return self.n_pairs

    def _flag_pairs(self) -> None:
        """pair_on for the list in hand at the current points and normals."""
        if self.element_gate:
            wp.launch(
                flag_pairs_by_element,
                dim=self.launch_dim(),
                inputs=[
                    self.pairs,
                    self.n_pairs_dev,
                    self.pts,
                    self.normals,
                    self.ref_pts,
                    self.body,
                    self.pair_class,
                    self.r_out,
                    f64(self.w_tol),
                    f64(self.gate_r0_min),
                    self.point_facet,
                    self.facet_points,
                    self.primary_body,
                    f64(self.gate_r0_min if self.gate_points else 0.0),
                ],
                outputs=[self.pair_on],
                device=self.device,
            )
            return
        if not self.gate_at_evaluation:
            return
        wp.launch(
            flag_pairs,
            dim=self.launch_dim(),
            inputs=[
                self.pairs,
                self.n_pairs_dev,
                self.pts,
                self.normals,
                self.radius,
                self.body,
                self.pair_class,
                self.r_out,
                f64(self.w_tol),
            ],
            outputs=[self.pair_on],
            device=self.device,
        )

    def check_overflow(self) -> bool:
        """Host read of the pair count. On overflow the buffer is regrown, the
        device count is reset to zero so that no kernel consumes the incomplete
        list, and True is returned: the caller must build again."""
        self.n_pairs = int(self.n_pairs_dev.numpy()[0])
        self.count_known = True
        if self.n_pairs > self.capacity:
            self.capacity = int(1.5 * self.n_pairs) + 16
            self.pairs = wp.zeros(self.capacity, dtype=wp.vec2i, device=self.device)
            self.pair_on = wp.ones(self.capacity, dtype=int, device=self.device)
            self.n_pairs_dev.zero_()
            self.n_pairs = 0
            return True
        return False

    def pair_array(self) -> np.ndarray:
        """Host copy of the current pairs, [n_pairs, 2]."""
        self.check_overflow()
        return self.pairs.numpy()[: self.n_pairs].copy()
