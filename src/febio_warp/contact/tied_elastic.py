# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Tied-elastic contact in its penalty form, as a term of a run.

FEBio's `tied-elastic` interface with `laugon` PENALTY: two surfaces held
at the separation they have when the interface is activated. Compared with
FEBio 4.13.0 on stored cases (tests/test_tied_elastic.py). Design note:
docs/design/contact.md, "Tied-elastic contact".

It is the anchored-point force of docs/design/valve_workflow.md, section
4.1, with the points at the integration points of the primary facets: a
spring between each point and a material point of the secondary surface
that is chosen once. `tied-node-on-facet` (contact/tied.py) has the points
at the nodes and closes the gap; this interface keeps it.

FEBio counterpart
    FETiedElasticInterface (type "tied-elastic"), read at `e4df3f8`.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FETiedElasticInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FENormalProjection.cpp

    A pass has a primary and a secondary surface; with `two_pass` 1 a second
    pass has the two exchanged. At every integration point of a primary
    facet (2x2 Gauss on a quad4), with r the point, g_1 and g_2 its
    covariant vectors, J = |g_1 x g_2| and nu the current normal:

      activation   (Activate, InitialProjection, once, when the step in which
                   the interface starts to act begins.) The ray from r along
                   nu is intersected with the secondary facets
                   (FESurface::Intersect: the facet normal must oppose the
                   ray, and the point lie inside within `search_tol`). Of
                   those met at a ray parameter of absolute value below
                   `search_radius`, the one with the smallest absolute value
                   is taken (FENormalProjection::Project2). The facet, the
                   facet coordinates (r, s) and the gap vector
                   G = q(r, s) - r are kept for good. A point with no such
                   facet is not tied.
      gap          dg = q(r, s) - r - G, with q the point of the kept facet
                   at the kept coordinates now (ProjectSurface): the change
                   of the separation since activation, a vector.
      force        t = eps dg. On node k of the primary facet H_k t J w, on
                   node l of the secondary facet -H_l(r, s) t J w, with the
                   current J (LoadVector).
      stiffness    with N = (H_k, -H_l(r, s)) over the nodes of the two
                   facets and a_c = nu x (g_2 G_r,c - g_1 G_s,c) for a
                   primary node c, which is minus the derivative of J
                   (StiffnessMatrix):

                       K_ab  = eps J w N_a N_b I
                       K_ac += w N_a t a_c^T          (c on the primary)

                   That is the exact derivative of the force, and it is not
                   symmetric. With the interface's `symmetric_stiffness` 1,
                   which is FEBio's default for this interface, the second
                   part is replaced by its symmetric part.
      release      none.

    The solver of a step has a `symmetric_stiffness` of its own, "symmetric"
    by default; FEBio then assembles into a symmetric matrix format, which
    with MKL Pardiso keeps the entries with row >= column
    (CompactSymmMatrix::Assemble). With the interface's non-symmetric
    stiffness Newton then factors L + L^T - D of it, which changes the
    iterations and not the converged state. Followed here
    (`febio_symmetric_storage`), with the equations in the order of the
    field table.

Same as FEBio
    All of the above for `laugon` PENALTY; the parameter names; a penalty on
    a load curve; an interface declared in a step.

Different, and why
    The candidates of the projection: every secondary facet is tried on the
    device, where FEBio takes them from an octree. Where two facets are met
    at the same distance (a ray through a shared edge of a flat surface) the
    lower index wins here, and FEBio's choice follows the order of its
    octree.

    The tangent is in a matrix of its own (`contact_matrix`), as for the
    other contact terms, since the facets are found when the run starts.

Not built (refused by the coverage report)
    Augmented Lagrangian; `auto_penalty` (built with `sliding-elastic`
    between two deformable bodies, and to be shared from there); facets
    other than quad4; a load curve on a setting other than the penalty.

Gradients
    Refused (`adjoint_ready` False): the anchors are kept for the state being
    solved, and the adjoint does not put them back per state, as it does for
    `sticky` and `tied-node-on-facet` (contact/anchored.py, HISTORY_HELD of
    sensitivity/adjoint.py). After activation nothing here is an
    event, and with `symmetric_stiffness` 0 the stiffness is the exact
    derivative of the force.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from .in_run import _mask_rows_and_columns
from .sliding_elastic import _GR, _GS, _H, _ray_quad

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "tied-elastic"

_FIXED_SETTINGS = {"auto_penalty": 0}
_READ = ("penalty", "two_pass", "search_tol", "search_radius", "symmetric_stiffness", "flip_primary", "flip_secondary")
# No effect here: augmentation settings with PENALTY; `knmult`, which
# FETiedElasticInterface declares and does not use; `update_penalty`
# without `auto_penalty`.
_NO_EFFECT = ("tolerance", "gaptol", "minaug", "maxaug", "knmult", "update_penalty")


def _surface_pair(record, model):
    return model.mesh.surface_pair(record.attrs.get("surface_pair"))


def _flag(record, tag, default=0):
    return bool(int(float(record.get(tag, default))))


def inspect_contact(record, model):
    """Coverage of one contact record: (status, note), or None if it is not tied-elastic."""
    if record.type != TYPE:
        return None
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return NOT_SUPPORTED, model.mesh.surface_pair_problem(record.attrs.get("surface_pair"))
    for which, name in zip(("primary", "secondary"), names):
        if any(t != "quad4" for t in model.mesh.surfaces[name].facet_types):
            return NOT_SUPPORTED, f"{which} facets other than quad4"
    if str(record.get("laugon", "PENALTY")).upper() not in ("PENALTY", "0"):
        return NOT_SUPPORTED, "augmented Lagrangian"
    for c in record.children:
        if c.tag in _FIXED_SETTINGS:
            if float(c.value) != _FIXED_SETTINGS[c.tag]:
                return NOT_SUPPORTED, f"{c.tag} = {c.value}"
        elif c.tag not in _READ and c.tag not in _NO_EFFECT and c.tag != "laugon":
            return NOT_SUPPORTED, f"setting {c.tag!r}"
        if c.tag in _READ and c.tag != "penalty" and c.attrs.get("lc"):
            return NOT_SUPPORTED, f"a load curve on {c.tag!r} (only the penalty's is read)"
    return IMPLEMENTED, (
        "penalty form: every integration point of the primary surface with a projection on the secondary "
        "(within search_radius) is tied to it when the interface is activated, at the separation it has then; "
        + ("two passes; " if _flag(record, "two_pass") else "")
        + (
            "FEBio's symmetric stiffness"
            if _flag(record, "symmetric_stiffness", 1)
            else "FEBio's stiffness, which is exact"
        )
        + "; tangent in a matrix of its own"
    )


# ---------------------------------------------------------------------------
# kernels


@wp.func
def _corner(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), facet: wp.vec4i, k: int):
    return X[facet[k]] + u[facet[k]]


@wp.func
def _quad_shape(r: wp.float64, s: wp.float64):
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    return wp.vec4d(
        q * (one - r) * (one - s), q * (one + r) * (one - s), q * (one + r) * (one + s), q * (one - r) * (one + s)
    )


@wp.func
def _on_facet(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), t: wp.vec4i, rs: wp.vec2d):
    Hm = _quad_shape(rs[0], rs[1])
    return Hm[0] * _corner(X, u, t, 0) + Hm[1] * _corner(X, u, t, 1) + Hm[2] * _corner(X, u, t, 2) + Hm[3] * _corner(X, u, t, 3)  # fmt: skip


@wp.kernel
def _initial_projection(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    facets: wp.array(dtype=wp.vec4i),  # (F,) entries of the nodes of each primary facet
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    targets: wp.array(dtype=wp.vec4i),  # (T,) the same for the secondary facets
    tol: wp.float64,
    radius: wp.float64,
    hit: wp.array(dtype=wp.int32),  # (4 F,) the secondary facet of each integration point, -1 for none
    where: wp.array(dtype=wp.vec2d),
    gap0: wp.array(dtype=vec3d),
):
    """FETiedElasticInterface::InitialProjection for every integration point
    of the primary surface of a pass. Selection only: never differentiated."""
    f, j = wp.tid()
    p = 4 * f + j
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facets[f], k)
        r += H[j][k] * x
        g1 += Gr[j][k] * x
        g2 += Gs[j][k] * x
    nu = wp.normalize(wp.cross(g1, g2))
    found = int(-1)
    best = wp.float64(0.0)
    rs = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    # FENormalProjection::Project2: the smallest |g| below the radius; the
    # lowest index wins a tie (k rises).
    for k in range(targets.shape[0]):
        t = targets[k]
        ok, g, c0, c1 = _ray_quad(r, nu, _corner(X, u, t, 0), _corner(X, u, t, 1), _corner(X, u, t, 2), _corner(X, u, t, 3), tol)  # fmt: skip
        if ok == 1 and wp.abs(g) < radius:
            if found < 0 or wp.abs(g) < best:
                found = k
                best = wp.abs(g)
                rs = wp.vec2d(c0, c1)
    hit[p] = found
    where[p] = rs
    if found >= 0:
        gap0[p] = _on_facet(X, u, targets[found], rs) - r
    else:
        gap0[p] = vec3d(wp.float64(0.0))


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),  # indices 4 f + j of the tied points
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    targets: wp.array(dtype=wp.vec4i),
    hit: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    gap0: wp.array(dtype=vec3d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    residual: wp.array(dtype=vec3d),
    traction: wp.array(dtype=vec3d),
):
    """residual += the forces of every tied point (LoadVector): H_k t J w on
    the primary facet and -H_l(r, s) t J w on the secondary, t = eps dg."""
    p = active[wp.tid()]
    f = p / 4
    j = p - 4 * f
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facets[f], k)
        r += H[j][k] * x
        g1 += Gr[j][k] * x
        g2 += Gs[j][k] * x
    t = targets[hit[p]]
    tr = (penalty[0] * factor[0]) * (_on_facet(X, u, t, where[p]) - r - gap0[p])
    traction[p] = tr
    force = (wp.length(wp.cross(g1, g2)) * weight[j]) * tr
    Hm = _quad_shape(where[p][0], where[p][1])
    for k in range(4):
        wp.atomic_add(residual, facets[f][k], H[j][k] * force)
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
    gap0: wp.array(dtype=vec3d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    symmetric: int,  # the interface's `symmetric_stiffness`
    base: int,  # where this pass starts in the triplet arrays
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """64 blocks per tied point: FETiedElasticInterface::StiffnessMatrix
    (module docstring)."""
    a = wp.tid()
    p = active[a]
    f = p / 4
    j = p - 4 * f
    start = base + 64 * a
    facet = facets[f]
    t = targets[hit[p]]
    eps = penalty[0] * factor[0]
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facet, k)
        r += H[j][k] * x
        g1 += Gr[j][k] * x
        g2 += Gs[j][k] * x
    area = wp.cross(g1, g2)
    J = wp.length(area)
    nu = area / J
    w = weight[j]
    tr = eps * (_on_facet(X, u, t, where[p]) - r - gap0[p])
    Hm = _quad_shape(where[p][0], where[p][1])
    identity = wp.identity(n=3, dtype=wp.float64)
    half = wp.float64(0.5)
    for row in range(8):
        node_row = facet[0]
        N_row = wp.float64(0.0)
        if row < 4:
            node_row = facet[row]
            N_row = H[j][row]
        else:
            node_row = t[row - 4]
            N_row = -Hm[row - 4]
        for col in range(8):
            node_col = facet[0]
            N_col = wp.float64(0.0)
            if col < 4:
                node_col = facet[col]
                N_col = H[j][col]
            else:
                node_col = t[col - 4]
                N_col = -Hm[col - 4]
            # a. the I term
            block = (eps * J * w * N_row * N_col) * identity
            # b. the A term: w N_a t a_c^T for a primary node c, with
            # a_c = nu x (g_2 G_r,c - g_1 G_s,c); or its symmetric part.
            if symmetric == 0:
                if col < 4:
                    block += (w * N_row) * wp.outer(tr, wp.cross(nu, Gr[j][col] * g2 - Gs[j][col] * g1))
            else:
                if col < 4:
                    block += (half * w * N_row) * wp.outer(tr, wp.cross(nu, Gr[j][col] * g2 - Gs[j][col] * g1))
                if row < 4:
                    block += (half * w * N_col) * wp.outer(wp.cross(nu, Gr[j][row] * g2 - Gs[j][row] * g1), tr)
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

    def __init__(self, facets, targets, device):
        on = dict(device=device)
        self.count = len(facets)
        self.facets = wp.array(facets, dtype=wp.vec4i, **on)
        self.targets = wp.array(targets, dtype=wp.vec4i, **on)
        points = 4 * self.count
        self.hit = wp.full(points, -1, dtype=wp.int32, **on)
        self.where = wp.zeros(points, dtype=wp.vec2d, **on)
        self.gap0 = wp.zeros(points, dtype=vec3d, **on)
        self.traction = wp.zeros(points, dtype=vec3d, **on)
        self.active_host = np.zeros(0, dtype=np.int32)
        self.active = wp.zeros(0, dtype=wp.int32, **on)

    def set_active(self, device) -> None:
        self.active_host = np.nonzero(self.hit.numpy() >= 0)[0].astype(np.int32)
        self.active = wp.array(self.active_host, dtype=wp.int32, device=device)


class TiedElastic(Term):
    """One "tied-elastic" interface in its penalty form.

    Args:
        record: The <contact type="tied-elastic"> Record.
        model: The Model, for the surface pair and the load curve.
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
        # flip_primary and flip_secondary reverse the facets of a surface (FESurface::Invert).
        flips = (_flag(record, "flip_primary"), _flag(record, "flip_secondary"))
        facets = []
        for surface, flip in zip(surfaces, flips):
            nodes = entry[np.array(surface.facets, dtype=np.int32)].astype(np.int32)
            facets.append(nodes[:, ::-1].copy() if flip else nodes)
        self.two_pass = _flag(record, "two_pass")
        self.passes = [_Pass(facets[0], facets[1], device)]
        if self.two_pass:
            self.passes.append(_Pass(facets[1], facets[0], device))
        self._facet_counts = tuple(len(s.facets) for s in surfaces)
        self.H = wp.array(_H, dtype=wp.vec4d, **on)
        self.Gr = wp.array(_GR, dtype=wp.vec4d, **on)
        self.Gs = wp.array(_GS, dtype=wp.vec4d, **on)
        self.weight = wp.array(np.ones(4), dtype=wp.float64, **on)
        self.search_tol = float(record.get("search_tol", 0.01))
        self.search_radius = float(record.get("search_radius", 1.0))
        # FEBio's default for this interface is the symmetric form.
        self.symmetric = int(_flag(record, "symmetric_stiffness", 1))
        # Without a penalty in the input FEBio's is 1 (the constructor of FETiedElasticInterface).
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc") if penalty is not None else None
        self.load_controller = int(lc) if lc else None
        self.penalty = wp.array(
            [float(penalty.value) if penalty is not None else 1.0], dtype=wp.float64, requires_grad=True, **on
        )
        self.factor = wp.array([1.0], dtype=wp.float64, **on)
        self._factor = 1.0
        self._activated = False
        self._triplets = None
        self._mirrored = None
        self._blocks = 0
        self._symmetric_by_step = _symmetric_storage_by_step(model)
        self._mirror = False

    @property
    def tied_points(self) -> int:
        return int(sum(len(p.active_host) for p in self.passes))

    # -- anchors ---------------------------------------------------------------

    def has_history(self) -> bool:
        """The anchors are history once the interface is activated, which a
        system that has not run yet is not (`restart_data` gives None)."""
        return True

    def history_shapes(self) -> dict | None:
        """The shapes of `restart_data`, before the interface is activated
        too: 4 integration points per facet of each pass."""
        points = 4 * sum(p.count for p in self.passes)
        return {"facet": (points,), "where": (points, 2), "gap": (points, 3)}

    def restart_data(self) -> dict | None:
        """The anchors: per integration point, the points of the first pass
        and then those of the second, the kept facet (-1 for none), its
        facet coordinates and the gap vector at activation. `facet` and
        `where` are the layout of the anchored-point term
        (contact/anchored.py, "The anchors and the State")."""
        if not self._activated:
            return None
        return {
            "facet": np.concatenate([p.hit.numpy() for p in self.passes]),
            "where": np.concatenate([p.where.numpy() for p in self.passes]),
            "gap": np.concatenate([p.gap0.numpy() for p in self.passes]),
        }

    def set_restart_data(self, data: dict | None, state: State) -> None:
        start = 0
        for each in self.passes:
            points = 4 * each.count
            if data is None:
                each.hit.fill_(-1)
            else:
                each.hit.assign(data["facet"][start : start + points])
                each.where.assign(data["where"][start : start + points])
                each.gap0.assign(data["gap"][start : start + points])
            each.set_active(self.device)
            start += points
        self._activated = data is not None

    # -- Term ----------------------------------------------------------------

    def activate(self, state: State) -> None:
        """An interface declared in a step: the projection of
        FETiedElasticInterface::Activate at the state the step starts from."""
        if not self._activated:
            self.update(state)

    def update(self, state: State) -> int:
        """The penalty at this time; the first update is the activation
        (InitialProjection). FETiedElasticInterface::Update evaluates the
        gaps of the anchors it has, which `residual` does here."""
        if self.load_controller is not None:
            self._factor = float(self.model.load_controller(self.load_controller).value(state.time))
            self.factor.assign([self._factor])
        if not self._activated:
            for each in self.passes:
                wp.launch(
                    _initial_projection,
                    dim=(each.count, 4),
                    inputs=[
                        self.X,
                        state.u,
                        each.facets,
                        self.H,
                        self.Gr,
                        self.Gs,
                        each.targets,
                        self.search_tol,
                        self.search_radius,
                    ],
                    outputs=[each.hit, each.where, each.gap0],
                    device=self.device,
                )
                each.set_active(self.device)
            self._activated = True
        return OK

    def _law(self, each):
        return [each.targets, each.hit, each.where, each.gap0, self.penalty, self.factor]

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        for each in self.passes:
            if not len(each.active_host):
                continue
            wp.launch(
                _add_forces,
                dim=len(each.active_host),
                inputs=[
                    self.X,
                    state.u,
                    each.active,
                    each.facets,
                    self.H,
                    self.Gr,
                    self.Gs,
                    self.weight,
                    *self._law(each),
                ],
                outputs=[out, each.traction],
                device=self.device,
            )

    def linearize(self, state: State, history: Any, exact: bool = False):
        """The blocks of FEBio's stiffness at `state`, kept as triplets for
        `contact_matrix` and `apply_own_tangent`. Returns None: nothing of
        this term is in the system's block buffer."""
        count = 64 * self.tied_points
        self._blocks = count
        self._mirror = self.febio_symmetric_storage and self._symmetric_by_step[state.step] and not exact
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
            if points:
                wp.launch(
                    _stiffness,
                    dim=points,
                    inputs=[
                        self.X,
                        state.u,
                        each.active,
                        each.facets,
                        self.H,
                        self.Gr,
                        self.Gs,
                        self.weight,
                        *self._law(each),
                        0 if exact else self.symmetric,
                        base,
                    ],
                    outputs=list(self._triplets),
                    device=self.device,
                )
            base += 64 * points
        return None

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def contact_matrix(self, free: wp.array):
        """The stiffness of the tied points at the last `linearize`, as a
        block matrix with the constrained rows and columns zeroed, or None
        while no point is tied or the penalty is zero."""
        if self._blocks == 0 or float(self.penalty.numpy()[0]) * self._factor == 0.0:
            return None
        triplets = self._triplets
        if self._mirror:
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
        """The number of tied points over all passes and, per integration
        point of the first pass, FEBio's traction eps dg at the last residual."""
        return {"tied points": self.tied_points, "contact traction": self.passes[0].traction.numpy().copy()}

    def surface_data(self, state: State | None = None) -> dict:
        """Zeros for `contact gap` and `contact pressure` on both surfaces:
        FETiedElasticSurface gives a vector gap and a traction, and does not
        fill what those two variables read (our reading; not compared with a
        plot file of FEBio)."""
        out = {
            name: {
                "contact gap": np.zeros(count),
                "contact pressure": np.zeros(count),
                "contact traction": np.zeros((count, 3)),
            }
            for name, count in zip(self.surface_names, self._facet_counts)
        }
        # FEPlotContactTraction: FETiedElasticSurface::GetContactTraction,
        # the mean over the points of the facet of the traction of each pass
        # (not compared with a plot file of FEBio).
        for k, name in enumerate(self.surface_names[: len(self.passes)]):
            each = self.passes[k]
            out[name]["contact traction"] = each.traction.numpy().reshape(-1, 4, 3).mean(axis=1)
        return out
