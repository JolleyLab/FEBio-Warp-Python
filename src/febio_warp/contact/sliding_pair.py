# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sliding-elastic contact between two surfaces that both move, as a term of a run.

FEBio's `sliding-elastic` interface in its penalty form, where the secondary
surface is on a deformable body (or on a rigid body the input moves):
compared with FEBio 4.13.0 on co07, co41 and, with friction, co47 of FEBio's
test suite and on stored cases (tests/test_sliding_pair.py); with tri3
facets, on either surface or mixed with quad4, against FEBio develop
(tests/test_sliding_tri3.py). Design note: docs/design/contact.md,
"Sliding-elastic between two deformable bodies".

The case of a fixed rigid target, which shape enforcement uses, is
contact/sliding_elastic.py (docs/design/shape_enforcement.md); this module
is what that one leaves out: forces on the secondary nodes, the stiffness
that couples the two surfaces, two passes, `auto_penalty`, an `offset`, and
the release of a point in tension when `tension` is 0.

FEBio counterpart
    FESlidingElasticInterface (type "sliding-elastic"), read at `e4df3f8`.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESlidingElasticInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEContactInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FENormalProjection.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FESurface.cpp

    A pass has a primary and a secondary surface; with `two_pass` 1 a second
    pass has the two exchanged, and its forces and stiffness are added. At
    every integration point of a primary facet (2x2 Gauss on a quad4,
    FE_QUAD4G4; on a tri3 FE_TRI3G3, the points (1/6, 1/6), (2/3, 1/6),
    (1/6, 2/3) with weight 1/6 and H = (1 - r - s, r, s)), with
    r the point, g_1 and g_2 its covariant vectors, J = |g_1 x g_2| and
    nu = g_1 x g_2 / J the current normal:

      projection   (ProjectSurface, called from Update in every update of the
                   model.) If the point has a secondary facet and the ray
                   from r along nu still meets it (FESurface::Intersect:
                   IntersectQuad, or IntersectTri for a tri3 facet, whose
                   (r, s) are its area coordinates; within `search_tol` in
                   facet coordinates), that facet is
                   kept. Otherwise, of the facets the ray meets at a ray
                   parameter above -`search_radius`, the one with the
                   smallest parameter is taken (FENormalProjection::Project).
      gap          g = nu . (r - q) + `offset`, with q the point of the
                   facet at the facet coordinates of the intersection:
                   positive where the surfaces overlap.
      penalty      eps = `penalty` times, with `auto_penalty` 1, a number per
                   primary facet (FEContactInterface::AutoPenalty): E A / V,
                   with A the reference area of the facet, V the reference
                   volume of the element under it and E the stiffness of
                   that element's material along the facet normal at no
                   strain as FEBio computes it (`_isotropic_modulus`: the
                   Young's modulus for a normal along an axis, less for an
                   oblique one); for a rigid body E / (1 - v^2). For any
                   other material this code reads, from its tangent at
                   F = I (`_modulus_from_tangent`):
                   isotropic Lee-Sacks with c0 scaled by tangent_scale, as
                   FEBio's Tangent has it, and an uncoupled material with
                   k I x I added to its deviatoric tangent. Computed at
                   activation.
      release      the point has no secondary facet after an update in which
                   g > `search_radius`, or, unless `tension` is 1, the
                   normal traction eps g is negative (ReleaseContactPoint).
                   It is then projected anew in the next update.
      force        t = -(eps g) nu. On node k of the primary facet
                   H_k t J w, on node l of the secondary facet
                   -H_l(r, s) t J w, with the current J (ContactTraction,
                   LoadVector). nu, g and (r, s) are those of the update.
      stiffness    the slip branch of StiffnessMatrix with `fric_coeff` 0 and
                   `knmult` 0. With N = (H_k, -H_l(r, s)) over the nodes of
                   the two facets, t_n = -eps g, A_c = ([g_2]x G_r,c -
                   [g_1]x G_s,c) / J for a primary node c, and
                   P_d = n (g^1 G_r,d + g^2 G_s,d)^T for a secondary node d,
                   with g^a the contravariant vectors of the secondary facet
                   at (r, s) and n its unit normal:

                       K_ab  = J w eps N_a N_b nu nu^T
                       K_ac += t_n J w N_a A_c          (c on the primary)
                       K_da -= t_n J w N_a P_d          (d on the secondary)

                   It is not symmetric and not the exact derivative of the
                   force (it leaves out how nu and the projection turn with
                   the secondary surface). The interface's own
                   `symmetric_stiffness` is read by FEBio and not used.

    The stiffness in a symmetric matrix. The solver of a step has its own
    `symmetric_stiffness`, "symmetric" by default, and FEBio then assembles
    into a symmetric matrix format, which keeps one triangle of whatever it
    is given. With MKL Pardiso that is CompactSymmMatrix, whose Assemble
    adds the entries with row >= column: Newton factors L + L^T - D, with L
    the lower triangle and D the diagonal of the assembled matrix. The
    converged state is not affected; the iterations are. On co07 (two
    passes, a symmetric solver): the suite's stored 182 iterations with the
    lower triangle mirrored and the norm to 3e-13; 185 with the stiffness as
    computed; and 188 with the upper triangle mirrored, which is what
    FEBio's skyline solver takes on the same commit and input. The right-hand
    side of a prescribed increment uses the element matrix as computed in
    every case (FELinearSystem::Assemble).
    Here the term mirrors the lower triangle of its own blocks in such a
    step (`febio_symmetric_storage`), with the equations in the order of the
    field table; every other term of a model of solids has a symmetric
    stiffness, for which that changes nothing.

Same as FEBio
    All of the above; the parameter names; a penalty on a load curve; the
    facets found at the last converged state when a time step is tried
    again (FEBio writes the surface data before a time step and reads it
    back after a failure).

Different, and why
    The candidates of a new projection. FEBio takes them from an octree of
    the secondary surface, the leaves the ray crosses within the search
    radius; here every secondary facet is tried on the device, and one
    counts if its ray parameter lies within the search radius on both sides
    (decision F3 of docs/design/shape_enforcement.md). The facet chosen is
    the same wherever one is in reach; where two facets are met at the same
    ray parameter (a ray through a shared edge of a flat surface) the lower
    index wins here, and FEBio's choice follows the order of its octree.

    The tangent is not in the system's block buffer: its pattern follows the
    projections. It is a matrix of its own (`contact_matrix`), as for the
    contact potential and the anchored-point term.

Friction
    `fric_coeff` above zero, `slip_tol`, and `knmult` 1 (which FEBio sets
    itself with friction): contact/sliding_friction.py has the stick and
    slip states and their stiffness; this term keeps the anchors and the
    displacements of the last converged state for them.

Not built (refused by the coverage report)
    Augmented Lagrangian; friction with `tension` 1 (FEBio stops);
    `seg_up`; `node_reloc`; shell bottoms; facets other than quad4 and
    tri3; friction and `knmult` 1 with tri3 facets (contact/sliding_friction.py
    has the quad4 rule only); `auto_penalty` on a material that is not read,
    has history or has axes given per element, on an element other than
    hex8 (so on no tri3 facet), and on a shell. A tri3 rule other than
    FE_TRI3G3 (the Control section's `integration`) is refused with the
    Control section.

Facets in the kernels
    A facet is four entries of the field table, a tri3 with -1 in the
    fourth place (as contact/sliding_elastic.py has its targets). Every
    facet has four places for its points; the fourth of a tri3 is never in
    contact. Point j of a facet reads row j of the shape tables, row j + 4
    for a tri3 (`_shape_tables`). With `flip_*` a tri3 is reversed as
    FESurface::Invert reverses it, (0, 2, 1). For quad4 facets the
    arithmetic is that of the quad4-only kernels it replaced.

Gradients
    Refused (`adjoint_ready` False). FEBio's stiffness is not the derivative
    of the force, and the exact one is not built for this case (it is for a
    fixed rigid target, contact/sliding_elastic.py). The facet of each point
    is an event, held as found, and the release of a point in tension is a
    kink of the force.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..constraints.rigid_parts import fixed_rigid_nodes
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from .in_run import _mask_rows_and_columns
from .sliding_elastic import _GR, _GS, _H, _ray_quad, _ray_triangle

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "sliding-elastic"

# Settings that are read, with the only value accepted where one is fixed.
_FIXED_SETTINGS = {
    "seg_up": 0,
    "node_reloc": 0,
    "shell_bottom_primary": 0,
    "shell_bottom_secondary": 0,
}
_READ = ("penalty", "auto_penalty", "two_pass", "tension", "offset", "search_tol", "search_radius",
         "flip_primary", "flip_secondary", "fric_coeff", "knmult", "slip_tol")  # fmt: skip
# No effect here: augmentation settings with PENALTY, the friction
# regularization without friction, FEBio's own choice of stiffness storage
# (which its StiffnessMatrix does not read), and `update_penalty`, which
# computes the same numbers again (the auto penalty is a property of the
# reference configuration and of the material at no strain).
_NO_EFFECT = ("tolerance", "gaptol", "minaug", "maxaug", "smooth_aug", "update_penalty", "symmetric_stiffness")


def _isotropic_modulus(params, n: np.ndarray) -> float:
    """FEBio's "normal component of the compliance" for an isotropic
    material at no strain, as FEContactInterface::AutoPenalty computes it.

    FEBio takes the tangent c at F = I (for neo-Hookean and isotropic
    elastic: lambda and mu of E and v), inverts it with tens4ds::inverse and
    contracts the result with the facet normal four times. That inverse is
    the inverse of the 6 x 6 matrix of the components c_ijkl in the order
    (xx, yy, zz, xy, yz, xz), read back as tensor components: it has no
    factors for the shear rows. The contraction is therefore
    m . M^-1 . m with m = (n_x^2, n_y^2, n_z^2, 2 n_x n_y, 2 n_y n_z,
    2 n_x n_z), which is 1 / E for a normal along an axis and smaller for
    an oblique one (the shear compliance enters four times over), where the
    compliance tensor itself gives 1 / E in every direction. Followed as it
    is, since the penalty of every facet that is not aligned with an axis
    depends on it.
    """
    E, v = float(params.get("E")), float(params.get("v", 0.0))
    lam = v * E / ((1.0 + v) * (1.0 - 2.0 * v))
    mu = 0.5 * E / (1.0 + v)
    M = np.zeros((6, 6))
    M[:3, :3] = lam
    M[np.arange(3), np.arange(3)] = lam + 2.0 * mu
    M[np.arange(3, 6), np.arange(3, 6)] = mu
    m = np.array([n[0] ** 2, n[1] ** 2, n[2] ** 2, 2.0 * n[0] * n[1], 2.0 * n[1] * n[2], 2.0 * n[0] * n[2]])
    return 1.0 / float(m @ np.linalg.solve(M, m))


#: Materials whose auto penalty is built: FEBio type -> a function of the
#: material's parameters and the unit normal of the facet at its center in
#: the reference configuration.
_NORMAL_MODULUS = {
    "neo-Hookean": _isotropic_modulus,
    "isotropic elastic": _isotropic_modulus,
    # FEContactInterface::AutoPenalty for a rigid material: E / (1 - v^2).
    "rigid body": lambda p, n: float(p.get("E", 1.0)) / (1.0 - float(p.get("v", 0.0)) ** 2),
}


_IDENTITY_KERNELS: dict = {}


def _tangent_at_identity(bound) -> np.ndarray:
    """(6, 6) the spatial tangent FEBio's Tangent gives the material at
    F = I, in FEBio's order (xx, yy, zz, xy, yz, xz): the model's tangent
    plus its `tangent_scale` term where it has one (isotropic Lee-Sacks
    scales c0 in Tangent, so FEBio's auto penalty sees the scale)."""
    from ..materials.febio import one_pass

    model = bound.model
    key = model.name
    if key not in _IDENTITY_KERNELS:
        combined = one_pass(model)
        correction = getattr(model, "newton_tangent_correction", None)
        pvec, gvec = model.param_vector(wp.float64), model.geometry_vector(wp.float64)
        mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

        def at_identity(params, geom, scale, out):
            F = wp.identity(n=3, dtype=wp.float64)
            _, c = combined(F, geom[0], params[0])
            if wp.static(correction is not None):
                c = c + correction(F, geom[0], params[0], scale)
            out[0] = c

        # The module postpones its annotations, so the kernel's are set here.
        at_identity.__annotations__ = {
            "params": wp.array(dtype=pvec),
            "geom": wp.array(dtype=gvec),
            "scale": wp.float64,
            "out": wp.array(dtype=mat66),
        }
        _IDENTITY_KERNELS[key] = (wp.kernel(at_identity, module="unique"), pvec, gvec, mat66)
    kernel, pvec, gvec, mat66 = _IDENTITY_KERNELS[key]
    out = wp.zeros(1, dtype=mat66, device="cpu")
    geometry = model.pack_geometry(1, **{k: np.asarray(v).ravel() for k, v in bound.geometry.items()})
    wp.launch(
        kernel,
        dim=1,
        inputs=[
            wp.array([model.pack(**bound.material.params_at(0.0))], dtype=pvec, device="cpu"),
            wp.array(geometry, dtype=gvec, device="cpu"),
            float(bound.tangent_scale),
        ],
        outputs=[out],
        device="cpu",
    )
    return out.numpy()[0]


def _modulus_from_tangent(model, material, n: np.ndarray) -> tuple:
    """(value, None) or (None, reason): FEContactInterface::AutoPenalty's
    1 / (n . (C^-1 : n x n) . n) for any material whose tangent this code
    evaluates, C the tangent at F = I (an uncoupled material: its
    deviatoric tangent plus k I x I, FEUncoupledMaterial::Tangent at J = 1,
    where the pressure is zero and U''(1) = k for both of FEBio's
    volumetric forms). The inverse is tens4ds::inverse, the 6 x 6 one with
    no factors on the shear rows (see `_isotropic_modulus`)."""
    from ..materials.febio import bind_material

    bound, issues = bind_material(material, model)
    uncoupled = any(i.status == NOT_SUPPORTED and "uncoupled" in (i.note or "") for i in issues)
    if uncoupled:
        bound, issues = bind_material(material, model, uncoupled=True)
    if bound is None or any(i.status == NOT_SUPPORTED for i in issues):
        return None, f"auto_penalty on material {material.type!r}: the material is not read"
    if bound.has_history:
        return None, f"auto_penalty on material {material.type!r}, which has history"
    if bound.maps:
        return None, f"auto_penalty on material {material.type!r} with axes given per element"
    c = _tangent_at_identity(bound)
    if uncoupled:
        c[:3, :3] += float(bound.material.params_at(0.0).get("k", 0.0))
    m = np.array([n[0] ** 2, n[1] ** 2, n[2] ** 2, 2.0 * n[0] * n[1], 2.0 * n[1] * n[2], 2.0 * n[0] * n[2]])
    return 1.0 / float(m @ np.linalg.solve(c, m)), None


def _surface_pair(record, model):
    return model.mesh.surface_pair(record.attrs.get("surface_pair"))


def _flag(record, tag, default=0):
    return bool(int(float(record.get(tag, default))))


def secondary_is_fixed_rigid(record, model) -> bool:
    """True where the secondary surface of the record lies on a fixed rigid
    body: the case of contact/sliding_elastic.py."""
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return False
    secondary = model.mesh.surfaces[names[1]]
    rigid = set(fixed_rigid_nodes(model).tolist())
    return set(np.unique(np.concatenate(secondary.facets)).tolist()) <= rigid


def _parents(model, surface):
    """For each facet of a surface: (block, row of the element in the block)
    of the element that has all its nodes, the first in the order of the
    mesh (FEBio: FESurfaceElement::m_elem[0])."""
    out = []
    for facet in surface.facets:
        found = None
        for block in model.mesh.blocks:
            has = np.isin(block.connectivity, np.asarray(facet)).sum(axis=1) == len(facet)
            if has.any():
                found = (block, int(np.nonzero(has)[0][0]))
                break
        out.append(found)
    return out


_G = 1.0 / np.sqrt(3.0)

#: FEBio's tri3 surface element FE_TRI3G3 (FECore/FEElementTraits.cpp,
#: FETri3G3): three points at (1/6, 1/6), (2/3, 1/6), (1/6, 2/3), weight 1/6
#: each, and FETri3's shape functions H = (1 - r - s, r, s). It is the rule
#: of every tri3 facet of a contact surface: FEModelBuilder::BuildSurface sets
#: m_ntri3, FE_TRI3G3 unless the Control section's `integration` says
#: otherwise (refused here), and FESlidingElasticInterface does not ask for
#: nodal integration.
_TRI_POINTS = np.array([[1.0 / 6.0, 1.0 / 6.0], [2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0]])
_TRI_WEIGHT = 1.0 / 6.0


def _shape_tables() -> tuple:
    """(H, Gr, Gs, weight) at the integration points, 8 rows: rows 0-3 the
    2x2 Gauss points of a quad4 (FE_QUAD4G4), rows 4-6 the three points of a
    tri3 (FE_TRI3G3) with a zero in the fourth place, row 7 zeros. A point
    j of facet f reads row j, plus 4 for a tri3 (fourth node -1)."""
    H, Gr, Gs = np.zeros((8, 4)), np.zeros((8, 4)), np.zeros((8, 4))
    H[:4], Gr[:4], Gs[:4] = _H, _GR, _GS
    for j, (r, s) in enumerate(_TRI_POINTS):
        H[4 + j, :3] = (1.0 - r - s, r, s)
        Gr[4 + j, :3] = (-1.0, 1.0, 0.0)
        Gs[4 + j, :3] = (-1.0, 0.0, 1.0)
    weight = np.zeros(8)
    weight[:4] = 1.0
    weight[4:7] = _TRI_WEIGHT
    return H, Gr, Gs, weight


def _padded(surface, entry, flip) -> np.ndarray:
    """The facets of a surface as rows of four entries of the field table, a
    tri3 with -1 in the fourth place. `flip` reverses them
    (FESurface::Invert): a quad4 as (3, 2, 1, 0), a cyclic shift of FEBio's
    (0, 3, 2, 1) kept as it was built; a tri3 as FEBio's (0, 2, 1)."""
    out = np.full((len(surface.facets), 4), -1, dtype=np.int32)
    for k, facet in enumerate(surface.facets):
        nodes = entry[np.asarray(facet, dtype=np.int32)].astype(np.int32)
        if flip:
            nodes = nodes[::-1] if len(nodes) == 4 else nodes[[0, 2, 1]]
        out[k, : len(nodes)] = nodes
    return out


def _points_per_facet(facets: np.ndarray) -> np.ndarray:
    """Integration points of each facet: 4 for a quad4, 3 for a tri3."""
    return np.where(facets[:, 3] < 0, 3, 4)


def _hex8_volume(x: np.ndarray) -> float:
    """Reference volume of a hex8 by its 2x2x2 Gauss rule (FESolidDomain::Volume)."""
    c = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=float,
    )
    volume = 0.0
    for r, s, t in c * _G:
        derivatives = 0.125 * np.stack(
            [
                c[:, 0] * (1 + c[:, 1] * s) * (1 + c[:, 2] * t),
                c[:, 1] * (1 + c[:, 0] * r) * (1 + c[:, 2] * t),
                c[:, 2] * (1 + c[:, 0] * r) * (1 + c[:, 1] * s),
            ],
            axis=1,
        )
        volume += float(np.linalg.det(x.T @ derivatives))  # the Jacobian dx_i / dxi_a, weight 1
    return volume


def _quad_area(x: np.ndarray) -> float:
    """Reference area of a quad4 by its 2x2 Gauss rule (FESurface::FaceArea)."""
    return float(sum(np.linalg.norm(np.cross(_GR[j] @ x, _GS[j] @ x)) for j in range(4)))


def auto_penalty(model, surface) -> tuple:
    """FEContactInterface::AutoPenalty for every facet of a surface.

    Returns:
        (values, problem): one number per facet, E A / V (module docstring),
        and None; or (None, the reason it cannot be computed here).
    """
    values = np.zeros(len(surface.facets))
    for k, (facet, parent) in enumerate(zip(surface.facets, _parents(model, surface))):
        if parent is None:
            continue  # FEBio: no element, a penalty of zero
        block, row = parent
        material = model.material(model.domain_of(block.name).material)
        if block.febio_type != "hex8":
            return None, f"auto_penalty on {block.febio_type} elements"
        volume = _hex8_volume(model.mesh.nodes[block.connectivity[row]])
        x = model.mesh.nodes[np.asarray(facet)]
        # The normal at the parametric center (FESurface::CoBaseVectors0 at (0, 0)).
        normal = np.cross(0.25 * (-x[0] + x[1] + x[2] - x[3]), 0.25 * (-x[0] - x[1] + x[2] + x[3]))
        normal /= np.linalg.norm(normal)
        if material.type in _NORMAL_MODULUS:
            modulus = _NORMAL_MODULUS[material.type](material.params, normal)
        else:
            modulus, problem = _modulus_from_tangent(model, material, normal)
            if problem:
                return None, problem
        values[k] = modulus * _quad_area(x) / volume
    return values, None


def inspect_contact(record, model):
    """Coverage of a sliding-elastic record whose secondary surface is not a
    fixed rigid body: (status, note)."""
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return NOT_SUPPORTED, model.mesh.surface_pair_problem(record.attrs.get("surface_pair"))
    surfaces = [model.mesh.surfaces[n] for n in names]
    for which, surface in zip(("primary", "secondary"), surfaces):
        if any(t not in ("quad4", "tri3") for t in surface.facet_types):
            return NOT_SUPPORTED, f"{which} facets other than quad4 and tri3 (with a secondary surface that can move)"
    tri3 = any(t == "tri3" for surface in surfaces for t in surface.facet_types)
    if str(record.get("laugon", "PENALTY")).upper() not in ("PENALTY", "0"):
        return NOT_SUPPORTED, "augmented Lagrangian"
    for c in record.children:
        if c.tag in _FIXED_SETTINGS:
            if float(c.value) != _FIXED_SETTINGS[c.tag]:
                return NOT_SUPPORTED, f"{c.tag} = {c.value} (with a secondary surface that can move)"
        elif c.tag not in _READ and c.tag not in _NO_EFFECT and c.tag != "laugon":
            return NOT_SUPPORTED, f"setting {c.tag!r}"
        if c.tag in _READ and c.tag != "penalty" and c.attrs.get("lc"):
            return NOT_SUPPORTED, f"a load curve on {c.tag!r} (only the penalty's is read)"
    friction = float(record.get("fric_coeff", 0.0))
    if friction != 0.0 and _flag(record, "tension"):
        return NOT_SUPPORTED, "fric_coeff with tension 1 (FEBio stops: the two cannot be used together)"
    if float(record.get("knmult", 0)) not in (0.0, 1.0):
        return NOT_SUPPORTED, f"knmult = {record.get('knmult')}"
    if tri3 and (friction != 0.0 or float(record.get("knmult", 0)) != 0.0):
        # contact/sliding_friction.py reads the quad4 rule only.
        return NOT_SUPPORTED, "fric_coeff or knmult 1 with tri3 facets (built for quad4 facets only)"
    if _flag(record, "auto_penalty"):
        sides = surfaces if _flag(record, "two_pass") else surfaces[:1]
        for surface in sides:
            _, problem = auto_penalty(model, surface)
            if problem:
                return NOT_SUPPORTED, problem
    return IMPLEMENTED, (
        ("penalty form with friction (stick and slip)" if friction else "penalty form without friction")
        + " between two surfaces that move: forces on both, "
        + ("two passes, " if _flag(record, "two_pass") else "one pass, ")
        + ("auto_penalty, " if _flag(record, "auto_penalty") else "")
        + ("tension, " if _flag(record, "tension") else "released in tension, ")
        + "FEBio's stiffness, which is not symmetric; tangent in a matrix of its own"
    )


# ---------------------------------------------------------------------------
# kernels


@wp.func
def _corner(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), facet: wp.vec4i, k: int):
    """Current position of node k of a facet; zero for the fourth place of a
    tri3 (-1), whose shape functions there are zero."""
    if facet[k] < 0:
        return vec3d(wp.float64(0.0))
    return X[facet[k]] + u[facet[k]]


@wp.func
def _row(facet: wp.vec4i, j: int):
    """Row of the shape tables for point j of a facet (`_shape_tables`)."""
    if facet[3] < 0:
        return j + 4
    return j


@wp.func
def _facet_shape(facet: wp.vec4i, r: wp.float64, s: wp.float64):
    """Shape functions of a secondary facet at (r, s): FETri3 (1 - r - s,
    r, s) for a tri3, the bilinear ones for a quad4."""
    if facet[3] < 0:
        return wp.vec4d(wp.float64(1.0) - r - s, r, s, wp.float64(0.0))
    return _quad_shape(r, s)


@wp.func
def _facet_shape_r(facet: wp.vec4i, r: wp.float64, s: wp.float64):
    if facet[3] < 0:
        return wp.vec4d(wp.float64(-1.0), wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
    return _quad_shape_r(s)


@wp.func
def _facet_shape_s(facet: wp.vec4i, r: wp.float64, s: wp.float64):
    if facet[3] < 0:
        return wp.vec4d(wp.float64(-1.0), wp.float64(0.0), wp.float64(1.0), wp.float64(0.0))
    return _quad_shape_s(r)


@wp.func
def _ray_facet(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), t: wp.vec4i, r: vec3d, nu: vec3d, tol: wp.float64):
    """FESurface::Intersect: IntersectTri for a tri3, IntersectQuad for a
    quad4. (hit, ray parameter, facet coordinates r and s)."""
    if t[3] < 0:
        ok, g, c0, c1 = _ray_triangle(r, nu, _corner(X, u, t, 0), _corner(X, u, t, 1), _corner(X, u, t, 2), tol)
        return ok, g, c0, c1
    ok, g, c0, c1 = _ray_quad(r, nu, _corner(X, u, t, 0), _corner(X, u, t, 1), _corner(X, u, t, 2), _corner(X, u, t, 3), tol)  # fmt: skip
    return ok, g, c0, c1


@wp.func
def _quad_shape(r: wp.float64, s: wp.float64):
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    return wp.vec4d(
        q * (one - r) * (one - s), q * (one + r) * (one - s), q * (one + r) * (one + s), q * (one - r) * (one + s)
    )


@wp.func
def _quad_shape_r(s: wp.float64):
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    return wp.vec4d(-q * (one - s), q * (one - s), q * (one + s), -q * (one + s))


@wp.func
def _quad_shape_s(r: wp.float64):
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    return wp.vec4d(-q * (one - r), -q * (one + r), q * (one + r), q * (one - r))


@wp.kernel
def _project(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facets: wp.array(dtype=wp.vec4i),  # (F,) entries of the nodes of each primary facet
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    targets: wp.array(dtype=wp.vec4i),  # (T,) the same for the secondary facets
    tol: wp.float64,
    radius: wp.float64,
    offset: wp.float64,
    tension: int,
    eps: wp.float64,  # the penalty at this time
    eps_facet: wp.array(dtype=wp.float64),  # (F,) the auto penalty of each primary facet, 1 without
    hit: wp.array(dtype=wp.int32),  # (4 F,) the secondary facet of each integration point, -1 for none
    where: wp.array(dtype=wp.vec2d),
    gap: wp.array(dtype=wp.float64),
    normal: wp.array(dtype=vec3d),
):
    """FESlidingElasticInterface::ProjectSurface for every integration point
    of the primary surface of a pass. Selection only: never differentiated.
    The fourth place of a tri3 is no point: never in contact."""
    f, j = wp.tid()
    p = 4 * f + j
    if facets[f][3] < 0 and j == 3:
        hit[p] = -1
        gap[p] = wp.float64(0.0)
        return
    row = _row(facets[f], j)
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facets[f], k)
        r += H[row][k] * x
        g1 += Gr[row][k] * x
        g2 += Gs[row][k] * x
    nu = wp.normalize(wp.cross(g1, g2))
    normal[p] = nu
    found = int(-1)
    rs = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    old = hit[p]
    if old >= 0:
        # "first see if the old intersected face is still good enough"
        ok, _g, c0, c1 = _ray_facet(X, u, targets[old], r, nu, tol)
        if ok == 1:
            found = old
            rs = wp.vec2d(c0, c1)
    if found < 0:
        # FENormalProjection::Project: the smallest ray parameter above
        # -radius; the lowest index wins a tie (k rises).
        best_g = wp.float64(0.0)
        for k in range(targets.shape[0]):
            ok, g, c0, c1 = _ray_facet(X, u, targets[k], r, nu, tol)
            if ok == 1 and g > -radius and g < radius:
                if found < 0 or g < best_g:
                    found = k
                    best_g = g
                    rs = wp.vec2d(c0, c1)
    if found < 0:
        hit[p] = -1
        gap[p] = wp.float64(0.0)
        return
    t = targets[found]
    Hm = _facet_shape(t, rs[0], rs[1])
    q = Hm[0] * _corner(X, u, t, 0) + Hm[1] * _corner(X, u, t, 1) + Hm[2] * _corner(X, u, t, 2) + Hm[3] * _corner(X, u, t, 3)  # fmt: skip
    g = wp.dot(nu, r - q) + offset
    Ln = eps * eps_facet[f] * g
    # "m_gap = (g <= m_srad ? g : 0)", and the gap stays where the point is released.
    if g <= radius:
        gap[p] = g
    else:
        gap[p] = wp.float64(0.0)
    if g > radius or (tension == 0 and Ln < wp.float64(0.0)):
        hit[p] = -1
        return
    hit[p] = found
    where[p] = rs


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),  # indices 4 f + j of the points with a secondary facet
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    targets: wp.array(dtype=wp.vec4i),
    hit: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    gap: wp.array(dtype=wp.float64),
    normal: wp.array(dtype=vec3d),
    tension: int,
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    eps_facet: wp.array(dtype=wp.float64),
    residual: wp.array(dtype=vec3d),
    pressure: wp.array(dtype=wp.float64),
):
    """residual += the forces of every point in contact (LoadVector with the
    slip branch of ContactTraction at `fric_coeff` 0): H_k t J w on the
    primary facet and -H_l(r, s) t J w on the secondary, t = -(eps g) nu."""
    p = active[wp.tid()]
    f = p / 4
    j = p - 4 * f
    pn = penalty[0] * factor[0] * eps_facet[f] * gap[p]
    if tension == 0 and pn <= wp.float64(0.0):
        return
    pressure[p] = pn
    row = _row(facets[f], j)
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facets[f], k)
        g1 += Gr[row][k] * x
        g2 += Gs[row][k] * x
    force = -(pn * wp.length(wp.cross(g1, g2)) * weight[row]) * normal[p]
    t = targets[hit[p]]
    Hm = _facet_shape(t, where[p][0], where[p][1])
    for k in range(4):
        if facets[f][k] >= 0:
            wp.atomic_add(residual, facets[f][k], H[row][k] * force)
        if t[k] >= 0:
            wp.atomic_sub(residual, t[k], Hm[k] * force)


@wp.kernel
def _stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    targets: wp.array(dtype=wp.vec4i),
    hit: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    gap: wp.array(dtype=wp.float64),
    normal: wp.array(dtype=vec3d),
    tension: int,
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    eps_facet: wp.array(dtype=wp.float64),
    base: int,  # where this pass starts in the triplet arrays
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """64 blocks per point in contact: the slip branch of
    FESlidingElasticInterface::StiffnessMatrix with `fric_coeff` 0 and
    `knmult` 0 (module docstring). The rows and columns of the fourth place
    of a tri3 are zero blocks on the first node of its facet."""
    a = wp.tid()
    p = active[a]
    f = p / 4
    j = p - 4 * f
    start = base + 64 * a
    facet = facets[f]
    j = _row(facet, j)
    t = targets[hit[p]]
    eps = penalty[0] * factor[0] * eps_facet[f]
    pn = eps * gap[p]
    nu = normal[p]
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facet, k)
        g1 += Gr[j][k] * x
        g2 += Gs[j][k] * x
    J = wp.length(wp.cross(g1, g2))
    Jw = J * weight[j]
    Hm = _facet_shape(t, where[p][0], where[p][1])
    Gmr = _facet_shape_r(t, where[p][0], where[p][1])
    Gms = _facet_shape_s(t, where[p][0], where[p][1])
    # Covariant and contravariant vectors and the unit normal of the
    # secondary facet at (r, s) (FESurface::ContraBaseVectors).
    m1 = vec3d(wp.float64(0.0))
    m2 = vec3d(wp.float64(0.0))
    for k in range(4):
        y = _corner(X, u, t, k)
        m1 += Gmr[k] * y
        m2 += Gms[k] * y
    a11 = wp.dot(m1, m1)
    a12 = wp.dot(m1, m2)
    a22 = wp.dot(m2, m2)
    det = a11 * a22 - a12 * a12
    c1 = (a22 * m1 - a12 * m2) / det
    c2 = (a11 * m2 - a12 * m1) / det
    n = wp.normalize(wp.cross(c1, c2))
    zero = mat33d(wp.float64(0.0))
    live = int(1)
    if tension == 0 and pn <= wp.float64(0.0):
        live = int(0)  # "only evaluate stiffness matrix if contact traction is non-zero"
    tn = -pn
    NN = eps * Jw * wp.outer(nu, nu)
    for row in range(8):
        node_row = facet[0]
        N_row = wp.float64(0.0)
        if row < 4:
            node_row = facet[row]
            N_row = H[j][row]
        else:
            node_row = t[row - 4]
            N_row = -Hm[row - 4]
        here = live
        if node_row < 0:
            node_row = facet[0]
            here = int(0)
        for col in range(8):
            node_col = facet[0]
            N_col = wp.float64(0.0)
            if col < 4:
                node_col = facet[col]
                N_col = H[j][col]
            else:
                node_col = t[col - 4]
                N_col = -Hm[col - 4]
            block = zero
            if node_col < 0:
                node_col = facet[0]
            elif here == 1:
                # a. the N x N term
                block = (N_row * N_col) * NN
                if col < 4:
                    # b. the change of the area vector of the primary facet:
                    # t_n J w N_a A_c, A_c = ([g_2]x G_r,c - [g_1]x G_s,c) / J
                    block += (tn * weight[j] * N_row) * (Gr[j][col] * wp.skew(g2) - Gs[j][col] * wp.skew(g1))
                if row >= 4:
                    # c. the motion of the point on the secondary facet:
                    # -t_n J w N_a P_d, P_d = n (g^1 G_r,d + g^2 G_s,d)^T
                    mb = Gmr[row - 4] * c1 + Gms[row - 4] * c2
                    block -= (tn * Jw * N_col) * wp.outer(n, mb)
            rows[start + 8 * row + col] = node_row
            cols[start + 8 * row + col] = node_col
            vals[start + 8 * row + col] = block


@wp.kernel
def _apply_triplets(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
    x: wp.array(dtype=vec3d),
    alpha: wp.float64,
    y: wp.array(dtype=vec3d),
):
    i = wp.tid()
    wp.atomic_add(y, rows[i], alpha * (vals[i] * x[cols[i]]))


@wp.kernel
def _lower_triangle_mirrored(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
    out_rows: wp.array(dtype=wp.int32),  # twice as long
    out_cols: wp.array(dtype=wp.int32),
    out_vals: wp.array(dtype=mat33d),
):
    """The triplets of L + L^T - D, with L the lower triangle and D the
    diagonal of the matrix of the triplets given: what FEBio's symmetric
    matrix format holds of a matrix that is not symmetric
    (CompactSymmMatrix::Assemble adds the entries with row >= column).
    Equations are ordered by entry of the field table and by component."""
    i = wp.tid()
    r = rows[i]
    c = cols[i]
    B = vals[i]
    zero = mat33d(wp.float64(0.0))
    out_rows[2 * i] = r
    out_cols[2 * i] = c
    out_rows[2 * i + 1] = c
    out_cols[2 * i + 1] = r
    if r > c:
        out_vals[2 * i] = B
        out_vals[2 * i + 1] = wp.transpose(B)
    elif r < c:
        out_vals[2 * i] = zero
        out_vals[2 * i + 1] = zero
    else:
        out_vals[2 * i] = mat33d(
            B[0, 0], B[1, 0], B[2, 0],
            B[1, 0], B[1, 1], B[2, 1],
            B[2, 0], B[2, 1], B[2, 2],
        )  # fmt: skip
        out_vals[2 * i + 1] = zero


def _symmetric_storage_by_step(model) -> list:
    """Per analysis step, True where FEBio's solver stores the stiffness in
    its symmetric format: `symmetric_stiffness` of the step's solver is
    "symmetric" (1), which is also FEBio's default (FESolver: m_msymm)."""
    out = []
    for step in model.steps:
        solver = step.control.child("solver") if step.control is not None else None
        value = (
            str(solver.get("symmetric_stiffness", "symmetric")).strip().lower() if solver is not None else "symmetric"
        )
        out.append(value in ("symmetric", "1"))
    return out


class _Pass:
    """One pass: the integration points of one surface against the facets of the other."""

    def __init__(self, facets, targets, eps_facet, device):
        on = dict(device=device)
        self.count = len(facets)
        self.facets = wp.array(facets, dtype=wp.vec4i, **on)
        self.targets = wp.array(targets, dtype=wp.vec4i, **on)
        self.eps_facet = wp.array(eps_facet, dtype=wp.float64, **on)
        points = 4 * self.count
        self.hit = wp.full(points, -1, dtype=wp.int32, **on)
        self.where = wp.zeros(points, dtype=wp.vec2d, **on)
        self.gap = wp.zeros(points, dtype=wp.float64, **on)
        self.normal = wp.zeros(points, dtype=vec3d, **on)
        self.pressure = wp.zeros(points, dtype=wp.float64, **on)
        self.kept = (wp.clone(self.hit), wp.clone(self.where))
        # Friction: the anchors of the time step being solved (the facet and
        # its coordinates at the last converged state: FEBio's m_pmep and
        # m_rsp), and whether a point took the stick branch in the last residual.
        self.prev_hit = wp.clone(self.hit)
        self.prev_where = wp.clone(self.where)
        self.stick = wp.zeros(points, dtype=wp.int32, **on)
        self.active_host = np.zeros(0, dtype=np.int32)
        self.active = wp.zeros(0, dtype=wp.int32, **on)

    def set_active(self, device) -> None:
        index = np.nonzero(self.hit.numpy() >= 0)[0].astype(np.int32)
        if not np.array_equal(index, self.active_host):
            self.active_host = index
            self.active = wp.array(index, dtype=wp.int32, device=device)


class SlidingElasticPair(Term):
    """One "sliding-elastic" interface between two surfaces that move, in
    its penalty form without friction.

    Args:
        record: The <contact type="sliding-elastic"> Record.
        model: The Model, for the surface pair, the materials and the load curve.
        fields: The field table; surface points move with the `displacement` entries of their nodes.
        device: The Warp device.
    """

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"
    #: The adjoint refuses a system with this term (module docstring, "Gradients").
    adjoint_ready = False
    #: In a step whose solver asks for a symmetric stiffness, give Newton the
    #: stiffness as FEBio's symmetric matrix format holds it (module
    #: docstring). False: the stiffness as FEBio computes it, in every step.
    febio_symmetric_storage = True

    def __init__(self, record, model, fields, device):
        self.name = record.name or record.attrs.get("surface_pair", TYPE)
        self.model = model
        self.device = device
        self.n = fields.count
        self.surface_names = _surface_pair(record, model)
        surfaces = [model.mesh.surfaces[n] for n in self.surface_names]
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        on = dict(device=device)
        self.X = wp.array(X, dtype=vec3d, **on)
        # flip_primary and flip_secondary reverse the facets of a surface
        # (FESurface::Invert), for both of its roles.
        flips = (_flag(record, "flip_primary"), _flag(record, "flip_secondary"))
        facets = [_padded(surface, entry, flip) for surface, flip in zip(surfaces, flips)]
        # Integration points of each facet of the primary of each pass.
        self._points = [_points_per_facet(f) for f in facets]
        self.two_pass = _flag(record, "two_pass")
        self.auto_penalty = _flag(record, "auto_penalty")
        scale = []
        for surface in surfaces:
            values = auto_penalty(model, surface)[0] if self.auto_penalty else np.ones(len(surface.facets))
            scale.append(values)
        self.passes = [_Pass(facets[0], facets[1], scale[0], device)]
        if self.two_pass:
            self.passes.append(_Pass(facets[1], facets[0], scale[1], device))
        self._facet_counts = tuple(len(s.facets) for s in surfaces)
        H, Gr, Gs, weight = _shape_tables()
        self.H = wp.array(H, dtype=wp.vec4d, **on)
        self.Gr = wp.array(Gr, dtype=wp.vec4d, **on)
        self.Gs = wp.array(Gs, dtype=wp.vec4d, **on)
        self.weight = wp.array(weight, dtype=wp.float64, **on)
        self.search_tol = float(record.get("search_tol", 0.01))
        self.search_radius = float(record.get("search_radius", 1.0))
        self.offset = float(record.get("offset", 0.0))
        self.tension = int(_flag(record, "tension"))
        # Friction. FEBio sets `knmult` to 1 whenever `fric_coeff` is not
        # zero (FESlidingElasticInterface::Init). The kernels of
        # contact/sliding_friction.py are used with friction or `knmult` 1;
        # without either, those of this module.
        self.fric_coeff = float(record.get("fric_coeff", 0.0))
        self.knmult = 1.0 if self.fric_coeff != 0.0 else float(record.get("knmult", 0))
        self.slip_tol = float(record.get("slip_tol", 0.0))
        self._general = self.fric_coeff != 0.0 or self.knmult != 0.0
        # The displacements of the last converged state (FEBio: the m_rp of
        # the nodes), which the slip of a time step is measured from; those
        # of the last residual, which a converged step keeps.
        self.u_prev = wp.zeros(self.n, dtype=vec3d, **on)
        self._u_kept = wp.zeros(self.n, dtype=vec3d, **on)
        self._u_trial = wp.zeros(self.n, dtype=vec3d, **on)
        self._scratch = wp.zeros(self.n, dtype=vec3d, **on)
        # Without a penalty in the input FEBio's is 1 (the constructor of FESlidingElasticInterface).
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc") if penalty is not None else None
        self.load_controller = int(lc) if lc else None
        self.penalty = wp.array(
            [float(penalty.value) if penalty is not None else 1.0], dtype=wp.float64, requires_grad=True, **on
        )
        self.factor = wp.array([1.0], dtype=wp.float64, **on)
        self._factor = 1.0
        self._time = None
        self._triplets = None
        self._mirrored = None
        self._blocks = 0
        # Per analysis step, whether the matrix Newton factors holds this
        # term's stiffness as FEBio's symmetric format would (module
        # docstring, "The stiffness in a symmetric matrix").
        self._symmetric_by_step = _symmetric_storage_by_step(model)
        self._symmetric = False
        #: Calls of `update`, and how many of them changed which points are
        #: in contact with which facet: the pattern of the tangent changes
        #: with it (docs/design/contact.md has what that costs).
        self.updates = 0
        self.pattern_changes = 0
        self._pattern = None

    @property
    def active_points(self) -> int:
        return int(sum(len(p.active_host) for p in self.passes))

    # -- projection state ------------------------------------------------------

    def _restore(self) -> None:
        for each in self.passes:
            wp.copy(each.hit, each.kept[0])
            wp.copy(each.where, each.kept[1])
            each.set_active(self.device)

    def commit(self, trial_history: Any) -> None:
        """Keep the facets of a converged step, and its displacements.

        With friction the facets kept are the projection of the converged
        state, also for a point that sticks, whose facet the last residual
        set back to its anchor: FESolidSolver2::PrepStep updates the model,
        which projects every point at the last converged state, before it
        calls the interface's PrepStep, which takes the anchors of the time
        step. So a point that sticks is held, in each time step, to where it
        was at the end of the one before (seen against FEBio on co47: with
        the first anchor kept instead, the third time step is 1e-5 off)."""
        if self._general and self._time is not None:
            self._project(self._u_trial)
        for each in self.passes:
            wp.copy(each.kept[0], each.hit)
            wp.copy(each.kept[1], each.where)
        wp.copy(self._u_kept, self._u_trial)

    @property
    def stick_points(self) -> int:
        """Points that took the stick branch in the last residual."""
        return int(sum(int(p.stick.numpy()[p.hit.numpy() >= 0].sum()) for p in self.passes))

    def rollback(self) -> None:
        self._restore()

    def restart_data(self) -> dict | None:
        """The facet and the facet coordinates of every integration point at
        the last converged state, the points of the first pass and then those
        of the second: the layout of the anchored-point term
        (contact/anchored.py, "The anchors and the State")."""
        return {
            "facet": np.concatenate([p.kept[0].numpy() for p in self.passes]),
            "where": np.concatenate([p.kept[1].numpy() for p in self.passes]),
        }

    def set_restart_data(self, data: dict | None, state: State) -> None:
        start = 0
        for each in self.passes:
            points = 4 * each.count
            if data is None:
                each.kept[0].fill_(-1)
            else:
                each.kept[0].assign(data["facet"][start : start + points])
                each.kept[1].assign(data["where"][start : start + points])
            start += points
        self._restore()
        self._time = None if data is None else state.time
        # The slip of the next time step is measured from `state`.
        if data is None:
            self._u_kept.zero_()
            # No time step sets the anchors of friction before the initial
            # accelerations of a dynamic run read them.
            self.u_prev.zero_()
            for each in self.passes:
                each.prev_hit.fill_(-1)
        else:
            wp.copy(self._u_kept, state.u)
        wp.copy(self._u_trial, self._u_kept)

    # -- Term ----------------------------------------------------------------

    def _project(self, u: wp.array) -> None:
        """The projection of every pass at displacements `u`, with the
        penalty of the current time (FESlidingElasticInterface::ProjectSurface)."""
        eps = float(self.penalty.numpy()[0]) * self._factor
        for each in self.passes:
            wp.launch(
                _project,
                dim=(each.count, 4),
                inputs=[
                    self.X,
                    u,
                    each.facets,
                    self.H,
                    self.Gr,
                    self.Gs,
                    each.targets,
                    self.search_tol,
                    self.search_radius,
                    self.offset,
                    self.tension,
                    eps,
                    each.eps_facet,
                ],
                outputs=[each.hit, each.where, each.gap, each.normal],
                device=self.device,
            )
            each.set_active(self.device)

    def update(self, state: State) -> int:
        """The penalty at this time and the projection of each pass
        (FESlidingElasticInterface::Update). A first update at a new time
        starts from the facets of the last converged state."""
        if self.load_controller is not None:
            self._factor = float(self.model.load_controller(self.load_controller).value(state.time))
            self.factor.assign([self._factor])
        first = self._time is None
        if not first and state.time != self._time:
            # A time step starts, or is tried again: the facets of the last
            # converged state, which are also the anchors of the step
            # (FESlidingElasticSurface::InitSlidingSurface, from PrepStep),
            # and its positions (the m_rp of the nodes).
            self._restore()
            for each in self.passes:
                wp.copy(each.prev_hit, each.kept[0])
                wp.copy(each.prev_where, each.kept[1])
            wp.copy(self.u_prev, self._u_kept)
        self._time = state.time
        self._project(state.u)
        self.updates += 1
        pattern = tuple(p.hit.numpy().tobytes() for p in self.passes)
        if pattern != self._pattern:
            self.pattern_changes += self._pattern is not None
            self._pattern = pattern
        if first:
            self.commit(None)  # FESlidingElasticInterface::Activate updates the interface once
        return OK

    def _law(self, each):
        return [each.targets, each.hit, each.where, each.gap, each.normal, self.tension, self.penalty, self.factor,
                each.eps_facet]  # fmt: skip

    def _friction(self):
        return [self.fric_coeff, self.knmult, self.slip_tol, self.offset]

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        """out += the contact forces of each pass, as external forces
        (FESlidingElasticInterface::LoadVector): `_add_forces` without
        friction, sliding_friction.add_forces with `fric_coeff` or `knmult`.
        Also sets each pass's contact pressure, positive in compression."""
        wp.copy(self._u_trial, state.u)
        for each in self.passes:
            each.pressure.zero_()
            if not len(each.active_host):
                continue
            shape = [each.active, each.facets, self.H, self.Gr, self.Gs, self.weight]
            if self._general:
                from . import sliding_friction

                wp.launch(
                    sliding_friction.add_forces,
                    dim=len(each.active_host),
                    inputs=[
                        self.X,
                        state.u,
                        self.u_prev,
                        *shape,
                        each.targets,
                        each.gap,
                        each.normal,
                        each.prev_hit,
                        each.prev_where,
                        self.tension,
                        self.penalty,
                        self.factor,
                        each.eps_facet,
                        *self._friction(),
                    ],
                    outputs=[each.hit, each.where, each.stick, out, each.pressure],
                    device=self.device,
                )
                continue
            wp.launch(
                _add_forces,
                dim=len(each.active_host),
                inputs=[self.X, state.u, *shape, *self._law(each)],
                outputs=[out, each.pressure],
                device=self.device,
            )

    def linearize(self, state: State, history: Any, exact: bool = False):
        """The blocks of FEBio's stiffness at `state`, kept as triplets for
        `contact_matrix` and `apply_own_tangent`. Returns None: nothing of
        this term is in the system's block buffer."""
        count = 64 * self.active_points
        self._blocks = count
        self._symmetric = self.febio_symmetric_storage and self._symmetric_by_step[state.step] and not exact
        if count == 0:
            return None
        if self._triplets is None or self._triplets[0].shape[0] != count:
            on = dict(device=self.device)
            self._triplets = (
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=mat33d, **on),
            )
        base = 0
        for each in self.passes:
            points = len(each.active_host)
            shape = [each.active, each.facets, self.H, self.Gr, self.Gs, self.weight]
            if points and self._general:
                from . import sliding_friction

                # FEBio's StiffnessMatrix evaluates the contact traction, and
                # with it stick or slip, itself: the same here, so that the
                # branch is that of this state whatever was called last.
                wp.launch(
                    sliding_friction.add_forces,
                    dim=points,
                    inputs=[
                        self.X,
                        state.u,
                        self.u_prev,
                        *shape,
                        each.targets,
                        each.gap,
                        each.normal,
                        each.prev_hit,
                        each.prev_where,
                        self.tension,
                        self.penalty,
                        self.factor,
                        each.eps_facet,
                        *self._friction(),
                    ],
                    outputs=[each.hit, each.where, each.stick, self._scratch, each.pressure],
                    device=self.device,
                )
                wp.launch(
                    sliding_friction.stiffness,
                    dim=points,
                    inputs=[
                        self.X,
                        state.u,
                        self.u_prev,
                        *shape,
                        each.targets,
                        each.hit,
                        each.where,
                        each.stick,
                        each.gap,
                        each.normal,
                        self.tension,
                        self.penalty,
                        self.factor,
                        each.eps_facet,
                        *self._friction(),
                        base,
                        8,
                    ],
                    outputs=list(self._triplets),
                    device=self.device,
                )
            elif points:
                wp.launch(
                    _stiffness,
                    dim=points,
                    inputs=[self.X, state.u, *shape, *self._law(each), base],
                    outputs=list(self._triplets),
                    device=self.device,
                )
            base += 64 * points
        return None

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def contact_matrix(self, free: wp.array):
        """FEBio's stiffness of the points in contact at the last
        `linearize`, as a block matrix with the constrained rows and columns
        zeroed, or None while no point is in contact."""
        if self._blocks == 0:
            return None
        triplets = self._triplets
        if self._symmetric:
            count = 2 * self._blocks
            if self._mirrored is None or self._mirrored[0].shape[0] != count:
                on = dict(device=self.device)
                self._mirrored = (
                    wp.zeros(count, dtype=wp.int32, **on),
                    wp.zeros(count, dtype=wp.int32, **on),
                    wp.zeros(count, dtype=mat33d, **on),
                )
            wp.launch(
                _lower_triangle_mirrored,
                dim=self._blocks,
                inputs=list(self._triplets),
                outputs=list(self._mirrored),
                device=self.device,
            )
            triplets = self._mirrored
        K = warp.sparse.bsr_from_triplets(self.n, self.n, *triplets, prune_numerical_zeros=False)
        nnz = K.nnz_sync()
        wp.launch(
            _mask_rows_and_columns,
            dim=nnz,
            inputs=[K.uncompress_rows()[:nnz], K.columns[:nnz], free, K.values[:nnz]],
            device=self.device,
        )
        return K

    def apply_own_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha K x with the unconstrained stiffness of the last `linearize`."""
        if self._blocks == 0:
            return
        wp.launch(
            _apply_triplets, dim=self._blocks, inputs=[*self._triplets, x, alpha], outputs=[y], device=self.device
        )

    def results(self) -> dict:
        """Per primary facet, the mean over its integration points of the gap
        and of the contact pressure of the first pass, and the number of
        points in contact over all passes."""
        first = self.passes[0]
        return {
            "contact gap": self._facet_mean(first.gap, 0),
            "contact pressure": self._facet_mean(first.pressure, 0),
            "active points": self.active_points,
            "stick points": self.stick_points,
        }

    def _facet_mean(self, values: wp.array, surface: int) -> np.ndarray:
        """Per facet of a primary surface, the mean over its integration
        points (the fourth place of a tri3 holds zero)."""
        each = self.passes[surface]
        return values.numpy().reshape(each.count, 4).sum(axis=1) / self._points[surface]

    def surface_data(self, state: State | None = None) -> dict:
        """Gap and pressure per facet by surface name: those of the pass in
        which the surface is the primary, zeros for the secondary of a single
        pass. With two passes FEBio adds to the pressure of each point the
        pressure of the other surface where it projects
        (UpdateContactPressures); that sum is not built, and the pressure
        here is that of the surface's own pass."""
        if state is not None:
            self.update(state)
            self.residual(state, None, wp.zeros(self.n, dtype=wp.vec3d, device=self.device))
        out = {}
        for k, name in enumerate(self.surface_names):
            if k < len(self.passes):
                each = self.passes[k]
                out[name] = {
                    "contact gap": self._facet_mean(each.gap, k),
                    "contact pressure": self._facet_mean(each.pressure, k),
                }
                if self.fric_coeff == 0.0:
                    # FEPlotContactTraction: FESlidingElasticSurface::
                    # GetContactTraction, the mean over the points of m_tr,
                    # which in the slip branch without friction is
                    # -nu Ln (UpdateContactPressures). With friction the
                    # tangential part is not kept here, and the variable is
                    # not given.
                    t = -each.normal.numpy() * each.pressure.numpy()[:, None]
                    out[name]["contact traction"] = t.reshape(each.count, 4, 3).mean(axis=1)
            else:
                zeros = np.zeros(self._facet_counts[k])
                out[name] = {"contact gap": zeros, "contact pressure": zeros.copy()}
                if self.fric_coeff == 0.0:
                    out[name]["contact traction"] = np.zeros((self._facet_counts[k], 3))
        return out
