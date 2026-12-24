"""Sliding-elastic contact with the tension flag, against a fixed rigid surface.

A `sliding-elastic` record whose secondary surface is not a fixed rigid body
(two deformable bodies, or a rigid body the input moves) is read by
contact/sliding_pair.py, which has forces on both surfaces, FEBio's
stiffness, two passes, `auto_penalty` and `tension` 0; `inspect_contact` and
`term` of this module choose between the two.

FEBio counterpart
    FESlidingElasticInterface (type "sliding-elastic"), in the one case that
    FEBio FINESSE uses for shape enforcement (Laurence et al., Ann Biomed Eng
    2025, doi 10.1007/s10439-024-03637-3; FEBio model repository, project
    137): penalty, one pass, no friction, `tension` 1, a secondary surface
    that is a fixed rigid body.

    At every integration point of a primary facet (2x2 Gauss on a quad4,
    FE_QUAD4G4), with r the point, g1 and g2 the covariant vectors,
    a = g1 x g2, J = |a| and nu = a / J the current normal:

      projection   q is where the ray from r along nu meets a secondary
                   facet (FENormalProjection, FESurface::Intersect). A
                   triangle with unit normal m is accepted if nu . m < 0 and
                   the point lies inside it within `search_tol` (in its
                   area coordinates). A quad4 is first tried as its two
                   triangles (nodes 0-1-3 and 2-3-1); if one is met, the
                   point on the bilinear patch is found by at most five
                   Newton iterations and accepted if the patch normal there
                   opposes the ray and the point lies inside within
                   `search_tol` (IntersectQuad). The facet found last time is kept
                   while the ray still meets it; otherwise, of the facets
                   met at a ray parameter above -search_radius, the one with
                   the smallest parameter is taken.
      gap          g = nu . (r - q) + offset
      traction     t = -(Lm + eps g) nu, with eps the penalty and Lm the
                   multiplier (zero with PENALTY). With `tension` 1 the
                   point stays active whatever the sign of the traction.
      force        on node k of the facet: f_k = H_k t J w, with the current
                   J (ContactTraction, LoadVector). The secondary nodes get
                   the opposite forces; here they are fixed.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FESlidingElasticInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FENormalProjection.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FESurface.cpp

Same as FEBio
    The integration points, the projection and its rule for choosing a
    facet, the gap, the traction and the nodal forces, the parameter names,
    and a penalty on a load curve.

Different, and why
    The tangent. FEBio's slip-branch stiffness is a long expression that
    this code does not transcribe. With a fixed target the force depends on
    the four nodes of the primary facet only, and its derivative is short:
    with A = nu J (the area vector, with the sign of `flip_primary`),
    dA_l = Gs_l [g1]x - Gr_l [g2]x and P = I - nu nu^T,

        K_kl = -df_k/dx_l = H_k w eps ( A (dg/dx_l)^T + g dA_l ),
        (dg/dx_l)^T = ( H_l m^T - g m^T P dA_l / J ) / (m . nu),

    with m the unit normal of the target where the ray meets it (for a quad4
    facet the normal of the bilinear patch at that point: to first order
    the patch is its tangent plane).

    That is the exact derivative of FEBio's force with the facet held, it is
    not symmetric, and it is what Newton and the adjoint both use. Converged
    results are compared with FEBio; iteration counts are not expected to
    match. The blocks couple the nodes of each primary facet with each other
    whatever the projection, so they go into the system's fixed block buffer.

    The search. FEBio limits the candidates with an octree and the search
    radius; here a facet is a candidate if its ray parameter lies within the
    search radius on both sides, which is this code's reading of that limit
    and not FEBio's code. The candidates come from Warp's bounding volume
    hierarchy of the fixed target (a wp.Mesh, built once), each tried with
    the same double precision test; `search = "all"` tries every facet
    instead and chooses the same one.

Augmented Lagrangian (`laugon` AUGLAG or 1; `SlidingElasticAugmented`, handoff AM, part AM2)
    FESlidingElasticInterface::Augment, frictionless, one pass, `tension` 1,
    read at e4df3f8 (docs/design/shape_enforcement.md, section 3, "The
    augmented Lagrangian of the two terms"). Each integration point has a
    multiplier Lm, zero at the start, in the traction above (the kernels
    have carried it from the start; the tangent's `pn dA` is its geometric
    part, so the tangent stays the exact derivative). After a converged
    iteration, with g the gaps of that iterate and eps the penalty at this
    time:

      skip         `tolerance` <= 0 and `gaptol` <= 0: converged, nothing
                   changes
      update       smooth_aug 0: Lm <- Lm + eps g at every point, on every
                   pass, also the one that reports converged. smooth_aug 1
                   on a primary of shells: Lm <- 0 (FEBio's traction from
                   the stress of the solid under a facet is zero for a
                   facet that has none, FEContactSurface::GetGPSurfaceTraction)
      norms        normL0, normL1: sums of squares of Lm before and after,
                   no square root; lnorm = |(normL1 - normL0) / normL1|
                   (the absolute difference for normL1 = 0); maxgap the
                   largest |g|
      convergence  not converged if gaptol > 0 and maxgap > gaptol, or if
                   tolerance > 0 and lnorm > tolerance, or while naug <
                   minaug; converged once naug >= maxaug
      release      in every update (ProjectSurface): a point with no
                   projection, or with g > search_radius (FEBio's gap is
                   positive into the target), loses its projection and its
                   multiplier. The penalty form does not apply the second
                   test (it is not part of what the penalty term was
                   compared on)
      history      the multipliers of the last converged time step are
                   kept, restored when a time step is tried again
                   (FEBio serializes m_Lmd), and in the restart record

    FEBio projects the surface again after the pass with the segment update
    forced; here every update projects, so the next one does the same.
    smooth_aug 1 on a primary facet of a solid element is refused: it needs
    FEBio's projection of the stress to the nodes, and no input here needs it.

Not implemented
    For a fixed rigid target: tri3 primary facets; two passes; auto_penalty;
    offset; `tension` 0, which the kernels carry but no FEBio reference here
    has checked (contact/sliding_pair.py has these for a secondary surface
    that can move). For either: friction; shell bottoms; seg_up. AUGLAG with
    `tension` 0 or smooth_aug 1 on solids.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..constraints.rigid_parts import fixed_rigid_nodes
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "sliding-elastic"

# 2x2 Gauss rule of FE_QUAD4G4 and the bilinear shape functions of FEBio's
# quad4 (nodes at (-1,-1), (1,-1), (1,1), (-1,1)).
_G = 1.0 / np.sqrt(3.0)
_GAUSS = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])
_CORNER = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_H = 0.25 * (1 + _GAUSS[:, None, 0] * _CORNER[None, :, 0]) * (1 + _GAUSS[:, None, 1] * _CORNER[None, :, 1])
_GR = 0.25 * _CORNER[None, :, 0] * (1 + _GAUSS[:, None, 1] * _CORNER[None, :, 1])
_GS = 0.25 * _CORNER[None, :, 1] * (1 + _GAUSS[:, None, 0] * _CORNER[None, :, 0])

# Settings that are read, with the only value accepted where one is fixed.
_FIXED_SETTINGS = {
    "auto_penalty": 0,
    "two_pass": 0,
    "seg_up": 0,
    "node_reloc": 0,
    "fric_coeff": 0,
    "shell_bottom_primary": 0,
    "shell_bottom_secondary": 0,
    "offset": 0,
    "tension": 1,
}
_READ = ("penalty", "search_tol", "search_radius", "flip_primary", "flip_secondary")
# No effect in the case read here: augmentation settings with PENALTY (read
# with AUGLAG), the friction regularization without friction, and FEBio's
# choice of stiffness.
_NO_EFFECT = ("tolerance", "gaptol", "minaug", "maxaug", "smooth_aug", "knmult", "update_penalty", "slip_tol",
              "symmetric_stiffness")  # fmt: skip
#: `laugon` as FEBio reads it (an enum: the word or its number), and whether
#: it is the augmented Lagrangian. FEBio's other values are refused.
_LAUGON = {"PENALTY": False, "0": False, "AUGLAG": True, "1": True}
#: Element types whose facets are faces of a solid (FEBio finds the element
#: under a surface facet; GetGPSurfaceTraction reads its stress only then).
_SOLID_TYPES = {"hex8", "hex20", "hex27", "tet4", "tet5", "tet10", "tet15", "tet20", "penta6", "penta15", "pyra5",
                "pyra13"}  # fmt: skip


def augmented(record) -> bool:
    """Whether the interface is enforced by augmented Lagrangian (`laugon` AUGLAG or 1)."""
    return _LAUGON.get(str(record.get("laugon", "PENALTY")).strip().upper(), False)


def _on_solids(facets, model) -> bool:
    """Whether any of `facets` (node index arrays) is a face of a solid element."""
    owners = {}
    for block in model.mesh.blocks:
        if block.febio_type in _SOLID_TYPES:
            for e, row in enumerate(block.connectivity):
                for i in row:
                    owners.setdefault(int(i), set()).add((block.name, e))
    for facet in facets:
        common = set.intersection(*(owners.get(int(i), set()) for i in facet))
        if common:
            return True
    return False


def _surface_pair(record, model):
    """Names of the primary and secondary surfaces of the interface, or None
    (model.Mesh.surface_pair, which also reads a pair of part lists)."""
    return model.mesh.surface_pair(record.attrs.get("surface_pair"))


def inspect_contact(record, model):
    """Coverage of one contact record: (status, note), or None if it is not sliding-elastic."""
    if record.type != TYPE:
        return None
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return NOT_SUPPORTED, model.mesh.surface_pair_problem(record.attrs.get("surface_pair"))
    primary, secondary = (model.mesh.surfaces[n] for n in names)
    rigid = set(fixed_rigid_nodes(model).tolist())
    if not set(np.unique(np.concatenate(secondary.facets)).tolist()) <= rigid:
        # A secondary surface that can move: the term of contact/sliding_pair.py.
        from . import sliding_pair

        return sliding_pair.inspect_contact(record, model)
    if any(t != "quad4" for t in primary.facet_types):
        return NOT_SUPPORTED, "primary facets other than quad4"
    if any(t not in ("tri3", "quad4") for t in secondary.facet_types):
        return NOT_SUPPORTED, "secondary facets other than tri3 and quad4"
    laugon = str(record.get("laugon", "PENALTY")).strip().upper()
    if laugon not in _LAUGON:
        return NOT_SUPPORTED, f"laugon {laugon!r} (PENALTY or AUGLAG)"
    auglag = _LAUGON[laugon]
    smooth = auglag and int(float(record.get("smooth_aug", 0))) != 0
    if smooth and _on_solids(primary.facets, model):
        return NOT_SUPPORTED, "smooth_aug 1 on a primary surface of solid elements"
    for c in record.children:
        if c.tag in _FIXED_SETTINGS:
            if float(c.value) != _FIXED_SETTINGS[c.tag]:
                return NOT_SUPPORTED, f"{c.tag} = {c.value}"
        elif c.tag not in _READ and c.tag not in _NO_EFFECT and c.tag != "laugon":
            return NOT_SUPPORTED, f"setting {c.tag!r}"
    if record.child("penalty") is None:
        return NOT_SUPPORTED, "no penalty"
    if not auglag:
        return IMPLEMENTED, ("penalty with tension against a fixed rigid surface; exact tangent, not FEBio's stiffness")
    form = (
        "smooth_aug 1 on shells: FEBio sets every multiplier to zero at each augmentation, so the run is the "
        "penalty run"
        if smooth
        else "smooth_aug 0: a multiplier per integration point, augmented after each converged iteration"
    )
    return IMPLEMENTED, (
        f"augmented Lagrangian with tension against a fixed rigid surface ({form}; "
        "FESlidingElasticInterface::Augment); exact tangent, not FEBio's stiffness"
    )


def term(record, model, fields, device):
    """The term that reads a sliding-elastic record: `SlidingElastic` for a
    secondary surface on a fixed rigid body (`SlidingElasticAugmented` with
    `laugon` AUGLAG), and `sliding_pair.SlidingElasticPair` for one that can
    move."""
    from . import sliding_pair

    if sliding_pair.secondary_is_fixed_rigid(record, model):
        cls = SlidingElasticAugmented if augmented(record) else SlidingElastic
        return cls(record, model, fields, device)
    return sliding_pair.SlidingElasticPair(record, model, fields, device)


@wp.func
def _ray_triangle(r: vec3d, nu: vec3d, y0: vec3d, y1: vec3d, y2: vec3d, tol: wp.float64):
    """IntersectTri of FECore/FESurface.cpp: (1 if the ray from r along nu
    meets the triangle, ray parameter g with q = r + g nu, the two area
    coordinates of q)."""
    e0 = y1 - y0
    e1 = y2 - y0
    m = wp.normalize(wp.cross(e0, e1))
    d = wp.dot(nu, m)
    hit = int(0)
    g = wp.float64(0.0)
    rs0 = wp.float64(0.0)
    rs1 = wp.float64(0.0)
    if d < wp.float64(0.0):  # the facet normal must oppose the ray
        g = wp.dot(m, y0 - r) / d
        q = r + g * nu
        g00 = wp.dot(e0, e0)
        g01 = wp.dot(e0, e1)
        g11 = wp.dot(e1, e1)
        det = g00 * g11 - g01 * g01
        b0 = wp.dot(e0, q - y0)
        b1 = wp.dot(e1, q - y0)
        rs0 = (g11 * b0 - g01 * b1) / det
        rs1 = (g00 * b1 - g01 * b0) / det
        if rs0 >= -tol and rs1 >= -tol and rs0 + rs1 <= wp.float64(1.0) + tol:
            hit = int(1)
    return hit, g, rs0, rs1


@wp.func
def _quad_newton(
    r: vec3d, nu: vec3d, y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, l1: wp.float64, l2: wp.float64, l3: wp.float64
):
    """One Newton iteration of IntersectQuad for r + l3 nu = sum H_k(l1, l2) y_k.
    Returns the new (l1, l2, l3), the size of the increment, and the two
    tangent vectors of the patch at the point the iteration started from."""
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    H0 = q * (one - l1) * (one - l2)
    H1 = q * (one + l1) * (one - l2)
    H2 = q * (one + l1) * (one + l2)
    H3 = q * (one - l1) * (one + l2)
    t1 = q * (-(one - l2) * y0 + (one - l2) * y1 + (one + l2) * y2 - (one + l2) * y3)
    t2 = q * (-(one - l1) * y0 - (one + l1) * y1 + (one + l1) * y2 + (one - l1) * y3)
    F = r + l3 * nu - H0 * y0 - H1 * y1 - H2 * y2 - H3 * y3
    A = wp.matrix_from_cols(-t1, -t2, nu)
    dx = -(wp.inverse(A) * F)
    return l1 + dx[0], l2 + dx[1], l3 + dx[2], wp.length(dx), t1, t2


@wp.func
def _ray_quad(r: vec3d, nu: vec3d, y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, tol: wp.float64):
    """IntersectQuad of FECore/FESurface.cpp: (hit, ray parameter g, l1, l2)."""
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    found = int(0)
    l1 = wp.float64(0.0)
    l2 = wp.float64(0.0)
    hit, g, rs0, rs1 = _ray_triangle(r, nu, y0, y1, y3, tol)
    if hit == 1:
        found = int(1)
        l1 = -one + two * rs0
        l2 = -one + two * rs1
    else:
        hit, g, rs0, rs1 = _ray_triangle(r, nu, y2, y3, y1, tol)
        if hit == 1:
            found = int(1)
            l1 = one - two * rs0
            l2 = one - two * rs1
    if found == 0:
        return 0, g, l1, l2
    l3 = g
    t1 = vec3d(wp.float64(0.0))
    t2 = vec3d(wp.float64(0.0))
    count = int(0)
    size = wp.float64(1.0)
    # "do ... while ((dx.norm() > 1e-7) && (nn < maxn))" with maxn = 5
    while count < 5 and size > wp.float64(1.0e-7):
        l1, l2, l3, size, t1, t2 = _quad_newton(r, nu, y0, y1, y2, y3, l1, l2, l3)
        count += 1
    if count == 5:
        return 0, l3, l1, l2
    # checkNormal, with the tangents of the last iteration as FEBio has them:
    # F1 x F2 = t1 x t2 must oppose the ray.
    if wp.dot(nu, wp.cross(t1, t2)) > wp.float64(0.0):
        return 0, l3, l1, l2
    if l1 >= -one - tol and l1 <= one + tol and l2 >= -one - tol and l2 <= one + tol:
        return 1, l3, l1, l2
    return 0, l3, l1, l2


@wp.func
def _ray_facet(X: wp.array(dtype=vec3d), facet: wp.vec4i, r: vec3d, nu: vec3d, tol: wp.float64):
    """FESurface::Intersect for a tri3 (fourth index -1) or a quad4 facet of
    the fixed target: (hit, ray parameter, two facet coordinates)."""
    if facet[3] < 0:
        hit, g, rs0, rs1 = _ray_triangle(r, nu, X[facet[0]], X[facet[1]], X[facet[2]], tol)
        return hit, g, rs0, rs1
    hit, g, l1, l2 = _ray_quad(r, nu, X[facet[0]], X[facet[1]], X[facet[2]], X[facet[3]], tol)
    return hit, g, l1, l2


@wp.func
def _point(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facet: wp.vec4i,
    H: wp.vec4d,
    Gr: wp.vec4d,
    Gs: wp.vec4d,
    sign: wp.float64,
):
    """Position, covariant vectors and signed area vector at an integration point."""
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = X[facet[k]] + u[facet[k]]
        r += H[k] * x
        g1 += Gr[k] * x
        g2 += Gs[k] * x
    return r, g1, g2, sign * wp.cross(g1, g2)


@wp.kernel
def _project(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    sign: wp.float64,
    targets: wp.array(dtype=wp.vec4i),
    tol: wp.float64,
    radius: wp.float64,
    mesh: wp.uint64,
    face_facet: wp.array(dtype=wp.int32),
    pieces: int,
    pad: wp.float32,
    hit: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
):
    """The secondary facet of every integration point, and the facet
    coordinates of the projection (ProjectSurface). Selection only: never
    differentiated."""
    f, j = wp.tid()
    r, _g1, _g2, A = _point(X, u, facets[f], H[j], Gr[j], Gs[j], sign)
    nu = wp.normalize(A)
    old = hit[4 * f + j]
    if old >= 0:
        # "first see if the old intersected face is still good enough"
        ok, _g, c0, c1 = _ray_facet(X, targets[old], r, nu, tol)
        if ok == 1:
            where[4 * f + j] = wp.vec2d(c0, c1)
            return
    best = int(-1)
    best_g = wp.float64(0.0)
    best_where = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    if mesh == wp.uint64(0):
        # Every facet of the target.
        for k in range(targets.shape[0]):
            ok, g, c0, c1 = _ray_facet(X, targets[k], r, nu, tol)
            if ok == 1 and g > -radius and g < radius:
                if best < 0 or g < best_g:  # the lowest index wins a tie: k rises
                    best = k
                    best_g = g
                    best_where = wp.vec2d(c0, c1)
    else:
        # Candidates from the bounding volume hierarchy of the target (a
        # wp.Mesh, single precision): the part of the line within the search
        # radius is cut into pieces and the facets whose boxes overlap the
        # box of a piece are tried, each with the same double precision test
        # as above. `pad` covers `search_tol` and the rounding of the boxes,
        # so no facet that the full loop would accept is missed.
        r32 = wp.vec3(wp.float32(r[0]), wp.float32(r[1]), wp.float32(r[2]))
        n32 = wp.vec3(wp.float32(nu[0]), wp.float32(nu[1]), wp.float32(nu[2]))
        rad32 = wp.float32(radius)
        step = wp.float32(2.0) * rad32 / wp.float32(pieces)
        margin = wp.vec3(pad, pad, pad)
        for piece in range(pieces):
            a = r32 + (-rad32 + step * wp.float32(piece)) * n32
            b = a + step * n32
            query = wp.mesh_query_aabb(mesh, wp.min(a, b) - margin, wp.max(a, b) + margin)
            face = int(0)
            while wp.mesh_query_aabb_next(query, face):
                k = face_facet[face]
                ok, g, c0, c1 = _ray_facet(X, targets[k], r, nu, tol)
                if ok == 1 and g > -radius and g < radius:
                    if best < 0 or g < best_g or (g == best_g and k < best):
                        best = k
                        best_g = g
                        best_where = wp.vec2d(c0, c1)
    hit[4 * f + j] = best
    where[4 * f + j] = best_where


@wp.func
def _gap(X: wp.array(dtype=vec3d), facet: wp.vec4i, where: wp.vec2d, r: vec3d, nu: vec3d):
    """Gap along nu from the held facet of the fixed target to r, and the
    unit normal of the target where the ray meets it.

    A triangle is its plane. For a quad4 the point on the bilinear patch is
    found again from the positions by Newton iterations that start at the
    stored facet coordinates (four are ample from there), so that the gap
    follows r and nu smoothly."""
    y0 = X[facet[0]]
    y1 = X[facet[1]]
    y2 = X[facet[2]]
    if facet[3] < 0:
        m = wp.normalize(wp.cross(y1 - y0, y2 - y0))
        return wp.dot(m, r - y0) / wp.dot(m, nu), m
    y3 = X[facet[3]]
    l1 = where[0]
    l2 = where[1]
    # Start the ray parameter on the tangent plane at the stored point.
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    y = (
        q * (one - l1) * (one - l2) * y0
        + q * (one + l1) * (one - l2) * y1
        + q * (one + l1) * (one + l2) * y2
        + q * (one - l1) * (one + l2) * y3
    )
    l3 = wp.dot(y - r, nu)
    t1 = vec3d(wp.float64(0.0))
    t2 = vec3d(wp.float64(0.0))
    size = wp.float64(0.0)
    for _it in range(4):
        l1, l2, l3, size, t1, t2 = _quad_newton(r, nu, y0, y1, y2, y3, l1, l2, l3)
    # One more evaluation gives the tangents at the converged point.
    _a, _b, _c, size, t1, t2 = _quad_newton(r, nu, y0, y1, y2, y3, l1, l2, l3)
    return -l3, wp.normalize(wp.cross(t1, t2))


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    sign: wp.float64,
    targets: wp.array(dtype=wp.vec4i),
    hit: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    tension: int,
    residual: wp.array(dtype=vec3d),
    gap: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    area: wp.array(dtype=vec3d),
):
    """residual += f_k at the four nodes of each primary facet. The gap is
    taken again here from the positions, with the facet held, so a tape
    through this kernel sees how the force follows the solution. Kept for
    the outputs: the gap, the pressure pn and the area vector w J nu of the
    point (zero where the point has no projection), so that the point's
    traction is -pn nu and its force -pn w J nu."""
    f, j = wp.tid()
    p = 4 * f + j
    k = hit[p]
    gap[p] = wp.float64(0.0)
    pressure[p] = wp.float64(0.0)
    area[p] = vec3d()
    if k < 0:
        return
    r, _g1, _g2, A = _point(X, u, facets[f], H[j], Gr[j], Gs[j], sign)
    nu = wp.normalize(A)
    g, _m = _gap(X, targets[k], where[p], r, nu)
    pn = multiplier[p] + penalty[0] * factor[0] * g
    gap[p] = g
    area[p] = weight[j] * A
    if tension == 0 and pn <= wp.float64(0.0):
        return
    pressure[p] = pn
    force = -(weight[j] * pn) * A  # t J w, with t = -pn nu and A = nu J
    for a in range(4):
        wp.atomic_add(residual, facets[f][a], H[j][a] * force)


@wp.kernel
def _release(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    sign: wp.float64,
    targets: wp.array(dtype=wp.vec4i),
    radius: wp.float64,
    where: wp.array(dtype=wp.vec2d),
    hit: wp.array(dtype=wp.int32),
    multiplier: wp.array(dtype=wp.float64),
):
    """The release of ProjectSurface with `tension` 1 (augmented form): a
    point with no projection, or whose gap exceeds the search radius, loses
    its projection and its multiplier (ReleaseContactPoint). Selection only."""
    f, j = wp.tid()
    p = 4 * f + j
    k = hit[p]
    if k < 0:
        multiplier[p] = wp.float64(0.0)
        return
    r, _g1, _g2, A = _point(X, u, facets[f], H[j], Gr[j], Gs[j], sign)
    g, _m = _gap(X, targets[k], where[p], r, wp.normalize(A))
    if g > radius:
        hit[p] = -1
        multiplier[p] = wp.float64(0.0)


@wp.kernel
def _stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    sign: wp.float64,
    targets: wp.array(dtype=wp.vec4i),
    hit: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    tension: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """Sixteen blocks per primary facet, summed over its four integration
    points: K_kl = -df_k/dx_l. See the module docstring.

    The blocks at 16 f are the facet's own. For each column b they are
    summed over the integration points in four local matrices, in the order
    of the points, and assigned once: Warp's deterministic mode refuses an
    array that takes `+=` (an atomic sum) and a direct write in one kernel
    (docs/design/linear_solve.md, "Repeatability from run to run"). The
    point, its gap and its pressure are computed again for each column."""
    f = wp.tid()
    facet = facets[f]
    for a in range(4):
        for b in range(4):
            rows[16 * f + 4 * a + b] = facet[a]
            cols[16 * f + 4 * a + b] = facet[b]
    eps = penalty[0] * factor[0]
    identity = wp.identity(n=3, dtype=wp.float64)
    for b in range(4):
        K0 = mat33d(wp.float64(0.0))
        K1 = mat33d(wp.float64(0.0))
        K2 = mat33d(wp.float64(0.0))
        K3 = mat33d(wp.float64(0.0))
        for j in range(4):
            k = hit[4 * f + j]
            if k < 0:
                continue
            r, g1, g2, A = _point(X, u, facet, H[j], Gr[j], Gs[j], sign)
            J = wp.length(A)
            nu = A / J
            g, m = _gap(X, targets[k], where[4 * f + j], r, nu)
            pn = multiplier[4 * f + j] + eps * g
            if tension == 0 and pn <= wp.float64(0.0):
                continue
            mnu = wp.dot(m, nu)
            P = identity - wp.outer(nu, nu)
            # dA/dx_b, and the gradient of the gap with respect to x_b.
            dA = sign * (Gs[j][b] * wp.skew(g1) - Gr[j][b] * wp.skew(g2))
            dg = (H[j][b] * m - (g / J) * (wp.transpose(dA) * (P * m))) / mnu
            # d(pn A)/dx_b = eps A dg^T + pn dA
            block = eps * wp.outer(A, dg) + pn * dA
            K0 += (weight[j] * H[j][0]) * block
            K1 += (weight[j] * H[j][1]) * block
            K2 += (weight[j] * H[j][2]) * block
            K3 += (weight[j] * H[j][3]) * block
        vals[16 * f + 0 + b] = K0
        vals[16 * f + 4 + b] = K1
        vals[16 * f + 8 + b] = K2
        vals[16 * f + 12 + b] = K3


class SlidingElastic(Term):
    """One "sliding-elastic" interface with tension against a fixed rigid surface.

    Args:
        record: The <contact type="sliding-elastic"> Record.
        model: The Model, for the surface pair and the load curve.
        fields: The field table; surface points move with the `displacement` entries of their nodes.
        device: The Warp device.
    """

    internal = False
    element_type = "contact"

    def __init__(self, record, model, fields, device):
        self.name = record.name or record.attrs.get("surface_pair", TYPE)
        self.model = model
        self.device = device
        self.n = fields.count
        self.surface_names = _surface_pair(record, model)
        primary, secondary = (model.mesh.surfaces[n] for n in self.surface_names)
        self._secondary_facets = len(secondary.facets)
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        facets = entry[np.array(primary.facets, dtype=np.int32)].astype(np.int32)
        flip = int(float(record.get("flip_secondary", 0)))
        targets = np.full((len(secondary.facets), 4), -1, dtype=np.int32)  # a tri3 keeps -1 in the fourth place
        for k, facet in enumerate(secondary.facets):
            nodes = entry[np.asarray(facet)]
            targets[k, : len(nodes)] = nodes[::-1] if flip else nodes  # FESurface::Invert
        self.count = len(facets)
        self.block_count = 16 * self.count
        self.X = wp.array(X, dtype=vec3d, device=device)
        self.facets = wp.array(facets, dtype=wp.vec4i, device=device)
        self.targets = wp.array(targets, dtype=wp.vec4i, device=device)
        #: How candidates for a lost projection are found: "bvh" (a wp.Mesh
        #: of the fixed target, built once) or "all" (every facet). Both
        #: apply the same test and choose the same facet.
        self.search = "bvh"
        # The target as triangles for the hierarchy: a quad4 gives its two
        # triangles 0-1-3 and 2-3-1 (as IntersectQuad splits it), each
        # pointing back to its facet.
        triangles, face_facet, longest = [], [], 0.0
        for k, facet in enumerate(targets):
            corners = X[facet[facet >= 0]]
            longest = max(longest, float(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).max()))
            for tri in [facet[:3]] if facet[3] < 0 else [facet[[0, 1, 3]], facet[[2, 3, 1]]]:
                triangles.append(tri)
                face_facet.append(k)
        used = np.unique(np.array(triangles))
        local = np.full(self.n, -1, dtype=np.int32)
        local[used] = np.arange(len(used), dtype=np.int32)
        self._mesh = wp.Mesh(
            points=wp.array(X[used].astype(np.float32), dtype=wp.vec3, device=device),
            indices=wp.array(local[np.array(triangles)].ravel(), dtype=wp.int32, device=device),
        )
        self._face_facet = wp.array(np.array(face_facet, dtype=np.int32), dtype=wp.int32, device=device)
        # A quad4 is a bilinear patch, which bulges out of its two triangles
        # by at most a quarter of its warp; half the longest edge bounds that
        # and the tolerance band together, generously.
        self._longest = longest
        self.H = wp.array(_H, dtype=wp.vec4d, device=device)
        self.Gr = wp.array(_GR, dtype=wp.vec4d, device=device)
        self.Gs = wp.array(_GS, dtype=wp.vec4d, device=device)
        self.weight = wp.array(np.ones(4), dtype=wp.float64, device=device)
        # flip_primary reverses the facets (FESurface::Invert), which turns
        # the normal over and leaves the set of integration points as it is.
        self.sign = -1.0 if int(float(record.get("flip_primary", 0))) else 1.0
        self.search_tol = float(record.get("search_tol", 0.01))
        self.search_radius = float(record.get("search_radius", 1.0))
        # Pieces of the search line: each about as long as a target facet.
        self.search_pieces = int(np.clip(np.ceil(2.0 * self.search_radius / max(longest, 1e-12)), 1, 64))
        self.tension = int(float(record.get("tension", 0)))
        self.hit = wp.full(4 * self.count, -1, dtype=wp.int32, device=device)
        # Facet coordinates of each projection: where a quad4 target is met.
        self.where = wp.zeros(4 * self.count, dtype=wp.vec2d, device=device)
        # The projection of the last converged state, which a retried time
        # step and a continued run start from (`commit`, `rollback`,
        # `restart_data`).
        self._kept_projection = (wp.clone(self.hit), wp.clone(self.where))
        self.gap = wp.zeros(4 * self.count, dtype=wp.float64, device=device)
        self.pressure = wp.zeros(4 * self.count, dtype=wp.float64, device=device)
        self.area = wp.zeros(4 * self.count, dtype=wp.vec3d, device=device)
        self.multiplier = wp.zeros(4 * self.count, dtype=wp.float64, device=device)
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc")
        self.load_controller = int(lc) if lc else None
        self.penalty = wp.array([float(penalty.value)], dtype=wp.float64, device=device, requires_grad=True)
        self.factor = wp.array([1.0], dtype=wp.float64, device=device)

    def _shape(self):
        return [self.facets, self.H, self.Gr, self.Gs]

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """The penalty at this time and the projection (FESlidingElasticInterface::Update)."""
        if self.load_controller is not None:
            self.factor.assign([float(self.model.load_controller(self.load_controller).value(state.time))])
        wp.launch(
            _project,
            dim=(self.count, 4),
            inputs=[
                self.X,
                state.u,
                *self._shape(),
                self.sign,
                self.targets,
                self.search_tol,
                self.search_radius,
                self._mesh.id if self.search == "bvh" else 0,
                self._face_facet,
                self.search_pieces,
                (self.search_tol + 0.5) * self._longest,
            ],
            outputs=[self.hit, self.where],
            device=self.device,
        )
        return OK

    def commit(self, trial_history: Any) -> None:
        """Keep the projection of a converged time step."""
        wp.copy(self._kept_projection[0], self.hit)
        wp.copy(self._kept_projection[1], self.where)

    def rollback(self) -> None:
        """A failed time step attempt: the projection of the last converged
        state, which FEBio's retry reads back from its dump (below). Found
        by the guard of the standing restart tests (Handoff BG, part BG4):
        without it a retry searches from where the failed attempt left the
        points, and takes other iterations."""
        wp.copy(self.hit, self._kept_projection[0])
        wp.copy(self.where, self._kept_projection[1])

    def restart_data(self) -> dict | None:
        """The projection of each integration point at the last converged
        state: its facet of the target (-1 for none) and the facet
        coordinates. `_project` starts its search there in the next time
        step, so a run continued without them starts from no projection and
        takes another path, ending 1.5e-4 of the largest displacement away on
        `se_al_dome_gaptol`. FEBio's dump keeps both:
        FESlidingElasticInterface::Serialize writes the facet coordinates
        with each point's data (m_rs) and the target element by
        SerializeElementPointers (m_pme). Found by the standing restart
        tests (Handoff BG, part BG4)."""
        return {"facet": self._kept_projection[0].numpy().copy(), "where": self._kept_projection[1].numpy().copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        """The projection of the converged `state`; none for an interface
        that does not act there (declared in a later step)."""
        if data is None:
            self.hit.fill_(-1)
            self.where.zero_()
        else:
            self.hit.assign(data["facet"])
            self.where.assign(data["where"])
        self.commit(None)

    def _law(self):
        return [self.targets, self.hit, self.where, self.penalty, self.factor, self.multiplier, self.tension]

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _add_forces,
            dim=(self.count, 4),
            inputs=[self.X, state.u, *self._shape(), self.weight, self.sign, *self._law()],
            outputs=[out, self.gap, self.pressure, self.area],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        # One tangent: the derivative of the force with the facets held.
        wp.launch(
            _stiffness,
            dim=self.count,
            inputs=[self.X, state.u, *self._shape(), self.weight, self.sign, *self._law()],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def surface_data(self, state: State | None = None) -> dict:
        """FEBio's surface outputs by surface name, as FEBio writes them in a
        single pass (seen in FEBio plot files of se_patch_to_target, 4.13.0
        and e4df3f8):

            contact gap,       per facet, the means of `results`; zeros on
            contact pressure   the secondary
            contact traction   per facet, the mean over the points of
                               m_tr = -nu Ln (FESlidingElasticSurface::
                               GetContactTraction; UpdateContactPressures
                               sets m_tr so in the slip branch, which is
                               the only one without friction); zeros on the
                               secondary
            contact force      one vector per surface, m_Ft, which
                               LoadVector sums over the points with pn not
                               zero: on the primary the sum of -pn w J nu,
                               the force the residual adds at the primary
                               nodes; on the secondary minus that, the sum
                               of the forces FEBio adds at its nodes (the
                               shape functions of the secondary facet sum
                               to one). Not FEBio's other interfaces: their
                               m_Ft is theirs.

        With `state`, the values are evaluated at it first. They are written
        by `residual`, which has not run for the state at time zero; FEBio
        has the gap of the undeformed model there, and zero pressure,
        traction and force (the load curve of the penalty is zero there in
        these inputs, and FEBio's m_Ft is zero until LoadVector runs)."""
        if state is not None:
            self.residual(state, None, wp.zeros(self.n, dtype=wp.vec3d, device=self.device))
        mine = self.results()
        pressure = self.pressure.numpy()
        area = self.area.numpy()
        length = np.linalg.norm(area, axis=1)
        nu = np.divide(area, length[:, None], out=np.zeros_like(area), where=length[:, None] > 0)
        traction = (-pressure[:, None] * nu).reshape(self.count, 4, 3).mean(axis=1)
        force = -(pressure[:, None] * area).sum(axis=0)
        zeros = np.zeros(self._secondary_facets)
        return {
            self.surface_names[0]: {
                "contact gap": mine["contact gap"],
                "contact pressure": mine["contact pressure"],
                "contact traction": traction,
                "contact force": force,
            },
            self.surface_names[1]: {
                "contact gap": zeros,
                "contact pressure": zeros.copy(),
                "contact traction": np.zeros((self._secondary_facets, 3)),
                "contact force": -force,
            },
        }

    def results(self) -> dict:
        """Per primary facet, as FEBio writes them for a surface: the mean
        over the integration points of the gap and of the contact pressure
        (FEBio's "contact gap" and "contact pressure")."""
        gap = self.gap.numpy().reshape(self.count, 4)
        pressure = self.pressure.numpy().reshape(self.count, 4)
        return {
            "contact gap": gap.mean(axis=1),
            "contact pressure": pressure.mean(axis=1),
            "active points": int((self.hit.numpy() >= 0).sum()),
        }


class SlidingElasticAugmented(SlidingElastic):
    """One "sliding-elastic" interface with tension against a fixed rigid
    surface, with `laugon` AUGLAG (or 1).

    The traction is t = -(Lm + eps g) nu with Lm the multiplier of the
    integration point; force and tangent are those of `SlidingElastic`,
    which carry Lm. `augment` is FESlidingElasticInterface::Augment; the
    release and the history are in the module docstring ("Augmented
    Lagrangian").

    Args:
        record: The <contact type="sliding-elastic"> Record.
        model: The Model, for the surface pair and the load curve.
        fields: The field table.
        device: The Warp device.
    """

    #: Gradients with multipliers are not built (handoff AM, part AM6: the
    #: derivative wanted depends on the objective and is designed first).
    adjoint_ready = False
    adjoint_refusal = (
        "augmented Lagrangian enforcement: gradients with multipliers are not designed yet "
        "(docs/design/shape_enforcement.md, section 8)"
    )

    def __init__(self, record, model, fields, device):
        super().__init__(record, model, fields, device)
        # FEBio's defaults (the constructor of FESlidingElasticInterface).
        self.tolerance = float(record.get("tolerance", 0.1))
        self.gaptol = float(record.get("gaptol", 0.0))
        self.minaug = int(float(record.get("minaug", 0)))
        self.maxaug = int(float(record.get("maxaug", 10)))
        #: smooth_aug 1 (on shells only; `inspect_contact` refuses it on solids).
        self.smooth = int(float(record.get("smooth_aug", 0))) != 0
        #: The multipliers of the last converged state.
        self._kept_multiplier = wp.clone(self.multiplier)
        #: The multipliers of the last residual, before the last augmentation.
        self._pass_multiplier = wp.clone(self.multiplier)
        #: What each augmentation found: (naug, lnorm, maxgap, converged),
        #: the two numbers FEBio logs as `D multiplier` and `maximum gap`.
        #: A skipped augmentation (both tolerances zero) adds nothing.
        self.augment_log = []
        # Whether an augmentation has been made since the last update: the
        # gap and pressure of the last residual are then FEBio's outputs.
        self._augmented_since_update = False

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """The projection of `SlidingElastic.update`, then FEBio's release."""
        self._augmented_since_update = False
        status = super().update(state)
        wp.launch(
            _release,
            dim=(self.count, 4),
            inputs=[self.X, state.u, *self._shape(), self.sign, self.targets, self.search_radius, self.where],
            outputs=[self.hit, self.multiplier],
            device=self.device,
        )
        return status

    def augment(self, state: State, naug: int) -> bool:
        """FESlidingElasticInterface::Augment at the converged iterate
        `state`, with the gaps of the last residual (zero at a point without
        a projection). See the module docstring."""
        if self.tolerance <= 0.0 and self.gaptol <= 0.0:
            # "Augmentation skipped since tolerance is zero."
            return True
        eps = float(self.penalty.numpy()[0]) * float(self.factor.numpy()[0])
        Lm = self.multiplier.numpy()
        g = self.gap.numpy()
        lm = np.zeros_like(Lm) if self.smooth else Lm + eps * g
        normL0 = float(np.sum(Lm * Lm))
        normL1 = float(np.sum(lm * lm))
        maxgap = float(np.max(np.abs(g))) if len(g) else 0.0
        lnorm = abs((normL1 - normL0) / normL1) if normL1 != 0.0 else abs(normL1 - normL0)
        converged = True
        if self.gaptol > 0.0 and maxgap > self.gaptol:
            converged = False
        if self.tolerance > 0.0 and lnorm > self.tolerance:
            converged = False
        if naug < self.minaug:
            converged = False
        if naug >= self.maxaug:
            converged = True
        # The update is made on every pass, also the one that has converged.
        wp.copy(self._pass_multiplier, self.multiplier)
        self.multiplier.assign(lm)
        self._augmented_since_update = True
        self.augment_log.append((naug, lnorm, maxgap, converged))
        return converged

    def report(self, entry, interface: int = 1) -> str:
        """FEBio's log lines of one entry of `augment_log`."""
        _naug, lnorm, maxgap, _converged = entry
        tol = f"{self.tolerance:15e}" if self.tolerance > 0 else "       ***"
        gtol = f"{self.gaptol:15e}" if self.gaptol > 0 else "       ***"
        return (
            f" sliding interface # {interface}\n"
            "                        CURRENT        REQUIRED\n"
            f"    D multiplier : {lnorm:15e}{tol}\n"
            f"    maximum gap  : {maxgap:15e}{gtol}\n"
        )

    def surface_data(self, state: State | None = None) -> dict:
        """As `SlidingElastic.surface_data`, except after an augmentation:
        FEBio's `contact pressure` is m_Ln, which UpdateContactPressures sets
        to Lm + eps g in every update and which the last augmentation of a
        time step does not change. So the values are those of the last
        residual, with the multipliers from before that augmentation, and
        are not evaluated again with the new ones. The same holds for the
        traction (m_tr, set with m_Ln) and the contact force (m_Ft, summed
        by the last LoadVector)."""
        return super().surface_data(None if self._augmented_since_update else state)

    def nodal_force(self, state: State, history: Any = None) -> np.ndarray:
        """`Term.nodal_force`, except after an augmentation: the force of
        the last residual, with the multipliers from before the
        augmentation, which is the force in equilibrium at the converged
        iterate and the one FEBio sums into `contact force`. Evaluated with
        the new multipliers it would include the next pass's update. The
        multipliers are left as the augmentation set them."""
        if not self._augmented_since_update:
            return super().nodal_force(state, history)
        now = wp.clone(self.multiplier)
        wp.copy(self.multiplier, self._pass_multiplier)
        out = wp.zeros(len(state.u), dtype=wp.vec3d, device=self.device)
        try:
            self.residual(state, history, out)
        finally:
            wp.copy(self.multiplier, now)
        return out.numpy().astype(np.float64)

    def begin_time_step(self) -> None:
        """A time step (or a new attempt at one) starts from the multipliers
        of the last converged state."""
        wp.copy(self.multiplier, self._kept_multiplier)

    def commit(self, trial_history: Any) -> None:
        super().commit(trial_history)
        wp.copy(self._kept_multiplier, self.multiplier)

    def rollback(self) -> None:
        super().rollback()
        wp.copy(self.multiplier, self._kept_multiplier)

    def restart_data(self) -> dict | None:
        """The projection (`SlidingElastic.restart_data`) and the multipliers
        of the last converged state, one per integration point (4 per
        primary facet, in the order of the facets)."""
        return {**super().restart_data(), "multiplier": self._kept_multiplier.numpy().copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        """The projection and the multipliers of the converged `state`; none
        and zero for an interface that does not act there (declared in a
        later step)."""
        super().set_restart_data(data, state)
        if data is None:
            self._kept_multiplier.zero_()
        else:
            self._kept_multiplier.assign(data["multiplier"])
        wp.copy(self.multiplier, self._kept_multiplier)
