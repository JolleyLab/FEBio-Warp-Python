# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's three-field solid, "three-field-solid", on hex8 and penta6.

Design note: docs/design/elements.md, sections 5 and 6.

FEBio counterpart
    FE3FieldElasticSolidDomain, which FESolidDomainFactory chooses for an
    uncoupled material on hex8, penta6 and pyra5 (not on tet4), unless the
    input says otherwise.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FE3FieldElasticSolidDomain.cpp
    Read at commit e4df3f8.

The formulation, as FEBio has it (UpdateElementStress, ElementMaterialStiffness,
ElementDilatationalStiffness)
    An uncoupled material has a deviatoric response and a volumetric energy
    U(J). The dilatation and the pressure are one number per element:

        eJ = v / V              current over reference volume of the element,
                                both by the element's integration rule
        ep = U'(eJ)             (plus a Lagrange multiplier term with the
                                augmented Lagrangian, which is off by default)

    The stress at an integration point is the deviatoric stress of the
    material at the point's own deformation gradient plus that pressure,

        sigma = dev(F) + ep 1,

    and the internal force is the usual integral of sigma grad N_a.

    The stiffness has three parts. The material part uses the tangent
    c = c_dev + ep (1 (x) 1 - 2 I4), the geometric part the stress above,
    both integrated as for any solid; and the dilatational part couples the
    nodes of one element through the element's pressure,

        K_ab += (U''(eJ) / V) g_a (x) g_b,    g_a = integral of grad N_a dv,

    where g_a is the derivative of the element's current volume with respect
    to the position of node a. The whole is the exact derivative of the
    internal force (checked against finite differences: decision E5 of the
    note).

Same as FEBio
    All of the above, and the augmented Lagrangian below.

alpha_f below 1 (a dynamic step with rhoi above 0)
    FEBio evaluates the whole domain at alpha_f x + (1 - alpha_f) x_n: the
    element volume, the pressure and the point data (UpdateElementStress),
    so the passes below read State.domain_u. Its stiffness has alpha_f on
    the material and geometric parts, and alpha_f squared on the
    dilatational part, because the vectors g_a are each formed with a
    weight of alpha_f (ElementDilatationalStiffness, "Jt = invjact(...) *
    m_alphaf") and enter as a product. The derivative of the internal force
    has alpha_f once. Newton gets FEBio's, the adjoint the derivative
    (`linearize`, exact).

    At alpha_f = 1/2 (rhoi = 1) FEBio replaces the stress: the deviatoric
    part gets the energy-conserving correction of the solid domain, and the
    pressure U'(eJ) is replaced by a difference quotient of U over the time
    step (`point_pass_midpoint`). The stiffness is unchanged, so it is not
    the derivative, and the adjoint refuses such a step.

How it is built
    A subclass of the brick domain (elements/brick_domain.py), which gives
    the element tables for hex8 and penta6, the internal force, the material
    and geometric stiffness, the mass and the outputs. Two passes replace
    its update: a kernel over the elements for eJ, ep, V and the vectors
    g_a, then a kernel over the points that reads ep. A third kernel adds
    the dilatational blocks, which are blocks the domain already has: the
    pattern does not change. The bulk modulus k is one of the material's
    parameters, so the tape passes through all three.

The augmented Lagrangian
    With `laugon` 1 on the domain each element carries a multiplier Lk
    (0 at the start), its pressure is ep = Lk / eJ + U'(eJ) and its
    dilatational stiffness gains -Lk / eJ^2. After a converged iteration
    `augment` makes FEBio's update Lk += k ln(eJ) until the norm of the
    multipliers changes by less than `atol` (FE3FieldElasticSolidDomain::
    Augment); the Newton loop then iterates again. Lk is history: it is
    committed with the step, restored on a retry and kept for a restart.
    The midpoint rule (alpha_f = 1/2) replaces the stress pressure by a
    difference quotient of U, which has no Lk, while its tangent keeps
    ep with Lk; followed as FEBio has it. Gradients are refused: Lk depends
    on the solutions of every augmentation before.
"""

# No `from __future__ import annotations` here: Warp evaluates the annotations
# of the kernels built in the closure below (pvec, gvec) when they are made.
from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State
from ..materials.status import NEGATIVE_JACOBIAN, NON_FINITE, OK
from ..materials.volumetric import make_volumetric
from .brick_domain import _EPSILON, BrickDomain, mat66d

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "three-field-solid"
# FE3FieldElasticShellDomain: the same element pass on the solid a shell's two
# faces make (quad4 as hex8, tri3 as penta6), in static steps only.
SHELL_TYPE = "three-field-shell"
#: Element shapes FEBio runs an uncoupled material on as three-field by
#: default (FESolidDomainFactory), of those this code has.
ELEMENTS = ("hex8", "penta6")
#: Settings of the domain record that are read. All four belong to the
#: augmented Lagrangian, off by FEBio's default.
SETTINGS = ("laugon", "atol", "minaug", "maxaug")

_KERNELS = {}


def _pressure_tangent() -> np.ndarray:
    """1 (x) 1 - 2 I4 as 6 x 6 in FEBio's tens4ds order xx, yy, zz, xy, yz,
    xz: dyad1s(1) has ones in the normal block, dyad4s(1) is
    diag(1, 1, 1, 1/2, 1/2, 1/2)."""
    out = np.zeros((6, 6))
    out[:3, :3] = 1.0
    out -= 2.0 * np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    return out


def _make_kernels(bound, nodes: int, points: int):
    """The three kernels of a three-field domain for one material tree, one
    number of element nodes and one number of integration points. Both
    numbers are constants of the kernels: Warp does not differentiate a loop
    of variable length that updates a local (brick_domain.py,
    `_make_state_kernels`)."""
    key = (bound.model.name, nodes, points)
    if key in _KERNELS:
        return _KERNELS[key]
    stress_and_tangent = bound.stress_and_tangent()  # the deviatoric response
    pvec = bound.model.param_vector(wp.float64)
    gvec = bound.model.geometry_vector(wp.float64)
    U, dU, d2U = make_volumetric(dict(bound.model.options)["pressure_model"])
    energy = bound.model.energy  # the deviatoric strain energy
    EPSILON = wp.constant(wp.float64(_EPSILON))
    K_INDEX = bound.model.param_names.index("k")  # the bulk modulus
    NODES = nodes
    POINTS = points
    Cp = wp.constant(mat66d(_pressure_tangent()))
    # gbar of one element, summed in the kernel and written once (element_pass).
    GBAR = wp.types.matrix(shape=(NODES, 3), dtype=wp.float64)

    def element_pass(
        X: wp.array2d(dtype=vec3d),
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),
        gw: wp.array(dtype=wp.float64),
        params: wp.array(dtype=pvec),
        Lk: wp.array(dtype=wp.float64),  # (E,) multiplier of the augmented Lagrangian
        eJ: wp.array(dtype=wp.float64),  # (E,) average dilatation
        ep: wp.array(dtype=wp.float64),  # (E,) pressure Lk h'(eJ) + U'(eJ)
        V0: wp.array(dtype=wp.float64),  # (E,) reference volume
        gbar: wp.array2d(dtype=vec3d),  # (E, nodes) integral of grad N_a dv
        status: wp.array(dtype=wp.int32),  # (E,)
    ):
        """eJ = v / V and ep = Lk h'(eJ) + U'(eJ) of one element, h = ln,
        and the derivative of its current volume with respect to its node
        positions. Lk is 0 unless the augmented Lagrangian is on.

        gbar[e] is the element's own: it is summed over the integration
        points in a local matrix, in the order of the points, and written
        once. Summed in place in gbar, the backward pass both changes and
        accumulates into the adjoint of gbar, which Warp's deterministic mode
        refuses (docs/design/linear_solve.md, "Repeatability from run to
        run")."""
        e = wp.tid()
        v = wp.float64(0.0)
        V = wp.float64(0.0)
        bad = int(0)
        G = GBAR()
        for q in range(POINTS):
            J0 = mat33d()
            Jt = mat33d()
            for i in range(NODES):
                dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                J0 = J0 + wp.outer(X[e, i], dn)
                Jt = Jt + wp.outer(X[e, i] + u[emap[e, i]], dn)
            detJ0 = wp.determinant(J0)
            detJt = wp.determinant(Jt)
            if detJ0 > wp.float64(0.0) and detJt > wp.float64(0.0):
                v += detJt * gw[q]
                V += detJ0 * gw[q]
                JtiT = wp.transpose(wp.inverse(Jt))
                for i in range(NODES):
                    G[i] = G[i] + (detJt * gw[q]) * (JtiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2]))
            else:
                bad = 1
        for a in range(NODES):
            gbar[e, a] = vec3d(G[a, 0], G[a, 1], G[a, 2])
        if bad == 1 or V <= wp.float64(0.0):
            status[e] = wp.static(NEGATIVE_JACOBIAN)
            eJ[e] = wp.float64(1.0)
            ep[e] = wp.float64(0.0)
            V0[e] = wp.float64(1.0)
            return
        status[e] = wp.static(OK)
        V0[e] = V
        eJ[e] = v / V
        ep[e] = Lk[e] / (v / V) + dU(v / V, params[0][K_INDEX])

    def point_pass(
        X: wp.array2d(dtype=vec3d),
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),
        gw: wp.array(dtype=wp.float64),
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
        by_point: int,  # 0: a geometry row per element; 1: per integration point
        ep: wp.array(dtype=wp.float64),
        sigma: wp.array2d(dtype=mat33d),
        c: wp.array2d(dtype=mat66d),
        grad: wp.array3d(dtype=vec3d),
        w: wp.array2d(dtype=wp.float64),
        status: wp.array2d(dtype=wp.int32),
    ):
        """Point data: the deviatoric stress and tangent of the material at
        the point, with the pressure of the element."""
        e, q = wp.tid()
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        detJ0 = wp.determinant(J0)
        detJt = wp.determinant(Jt)
        if detJ0 > wp.float64(0.0) and detJt > wp.float64(0.0):
            F = Jt * wp.inverse(J0)
            JtiT = wp.transpose(wp.inverse(Jt))
            s, cc = stress_and_tangent(F, geom[e * (1 + by_point * (POINTS - 1)) + q * by_point], params[0])
            if wp.isfinite(s) and wp.isfinite(cc):
                p = ep[e]
                sigma[e, q] = s + p * wp.identity(n=3, dtype=wp.float64)
                c[e, q] = cc + p * Cp
                w[e, q] = detJt * gw[q]
                for i in range(NODES):
                    grad[e, q, i] = JtiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                status[e, q] = wp.static(OK)
            else:
                status[e, q] = wp.static(NON_FINITE)
        else:
            status[e, q] = wp.static(NEGATIVE_JACOBIAN)

    def dilatational(
        params: wp.array(dtype=pvec),
        Lk: wp.array(dtype=wp.float64),
        eJ: wp.array(dtype=wp.float64),
        V0: wp.array(dtype=wp.float64),
        gbar: wp.array2d(dtype=vec3d),
        scale: wp.float64,
        vals: wp.array(dtype=mat33d),
    ):
        """vals += scale ((U''(eJ) + Lk h''(eJ)) / V) g_i (x) g_j:
        ElementDilatationalStiffness, h'' = -1 / eJ^2.
        `scale` is 1 unless alpha_f is below 1 (`linearize`). Not taped: the
        tangent is not differentiated."""
        e, i, j = wp.tid()
        J = eJ[e]
        k = scale * (d2U(J, params[0][K_INDEX]) - Lk[e] / (J * J)) / V0[e]
        t = (e * NODES + i) * NODES + j
        vals[t] = vals[t] + k * wp.outer(gbar[e, i], gbar[e, j])

    def point_pass_midpoint(
        X: wp.array2d(dtype=vec3d),
        emap: wp.array2d(dtype=wp.int32),
        u_alpha: wp.array(dtype=vec3d),  # (u + u_n) / 2
        u: wp.array(dtype=vec3d),  # at the end of the time step
        u_n: wp.array(dtype=vec3d),  # at its start
        dN: wp.array3d(dtype=wp.float64),
        gw: wp.array(dtype=wp.float64),
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
        by_point: int,  # 0: a geometry row per element; 1: per integration point
        ep: wp.array(dtype=wp.float64),  # (E,) U'(eJ), eJ at the midpoint
        eJ: wp.array(dtype=wp.float64),  # (E,) at the midpoint
        eJt: wp.array(dtype=wp.float64),  # (E,) at the end
        eJp: wp.array(dtype=wp.float64),  # (E,) at the start
        dt: wp.float64,
        energy_reference: int,
        sigma: wp.array2d(dtype=mat33d),
        c: wp.array2d(dtype=mat66d),
        grad: wp.array3d(dtype=vec3d),
        w: wp.array2d(dtype=wp.float64),
        status: wp.array2d(dtype=wp.int32),
    ):
        """Point data of the midpoint rule, alpha_f = 1/2
        (FE3FieldElasticSolidDomain::UpdateElementStress, "adjust stress for
        strain energy conservation"). With F the midpoint deformation, D the
        rate of deformation over the time step as in the solid domain
        (brick_domain.py, `update_midpoint`), W the deviatoric strain energy
        and U the volumetric one:

            s  = dev(F)
            s += D ((W(F_t) - W_p) / (dt J) - s : D) / (D : D)   if D : D > epsilon
            s += 1 (U(eJt) - U(eJp)) / (eJ (eJt - eJp))          if |eJt - eJp| > epsilon

        The last line stands in place of the pressure U'(eJ), which is not
        added at all when eJt = eJp. W_p is FEBio's m_Wp, which this domain
        stores as the deviatoric energy plus U(eJt) of the time step before
        ("store total strain energy density at current time"), while the W
        it is subtracted from is deviatoric only; followed as FEBio has it.
        The tangent keeps the pressure U'(eJ) (ElementMaterialStiffness)."""
        e, q = wp.tid()
        J0 = mat33d()
        Ja = mat33d()
        Jt = mat33d()
        Jp = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            k = emap[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Ja = Ja + wp.outer(Xi + u_alpha[k], dn)
            Jt = Jt + wp.outer(Xi + u[k], dn)
            Jp = Jp + wp.outer(Xi + u_n[k], dn)
        detJ0 = wp.determinant(J0)
        detJa = wp.determinant(Ja)
        if detJ0 > wp.float64(0.0) and detJa > wp.float64(0.0) and wp.determinant(Jt) > wp.float64(0.0):
            J0i = wp.inverse(J0)
            F = Ja * J0i
            Ft = Jt * J0i
            Fp = Jp * J0i
            JaiT = wp.transpose(wp.inverse(Ja))
            bulk = params[0][K_INDEX]
            g = geom[e * (1 + by_point * (POINTS - 1)) + q * by_point]
            s, cc = stress_and_tangent(F, g, params[0])
            Wt = energy(Ft, g, params[0])
            Wp = wp.float64(0.0)
            if energy_reference == 1:
                Wp = energy(Fp, g, params[0]) + U(eJp[e], bulk)
            L = (Ft - Fp) * wp.inverse(F) / dt
            D = wp.float64(0.5) * (L + wp.transpose(L))
            D2 = wp.ddot(D, D)
            if D2 > EPSILON:
                s = s + D * (((Wt - Wp) / (dt * wp.determinant(F)) - wp.ddot(s, D)) / D2)
            if wp.abs(eJt[e] - eJp[e]) > EPSILON:
                pressure = (U(eJt[e], bulk) - U(eJp[e], bulk)) / (eJ[e] * (eJt[e] - eJp[e]))
                s = s + pressure * wp.identity(n=3, dtype=wp.float64)
            if wp.isfinite(s) and wp.isfinite(cc):
                sigma[e, q] = s
                c[e, q] = cc + ep[e] * Cp
                w[e, q] = detJa * gw[q]
                for i in range(NODES):
                    grad[e, q, i] = JaiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                status[e, q] = wp.static(OK)
            else:
                status[e, q] = wp.static(NON_FINITE)
        else:
            status[e, q] = wp.static(NEGATIVE_JACOBIAN)

    kernels = tuple(
        wp.kernel(f, module="unique") for f in (element_pass, point_pass, dilatational, point_pass_midpoint)
    )
    _KERNELS[key] = kernels
    return kernels


class ThreeFieldDomain(BrickDomain):
    """FEBio "three-field-solid" on hex8 or penta6, or "three-field-shell" on
    quad4 or tri3, with an uncoupled material.

    A shell part comes as the solid of its two faces, as for "elastic-shell"
    (X and emap of the back and the front face; analysis/steps.py,
    select_domain), and `shell` is True. FE3FieldElasticShellDomain has the
    same element dilatation eJ = v / V, pressure U'(eJ) and dilatational
    stiffness, over the same points this code uses for "elastic-shell". It
    differs where alpha_f is
    below 1 (eJ at the end of the step, no alpha_f in the stiffness), so the
    coverage report refuses it in a dynamic step (decision E7 of
    docs/design/elements.md). Checked against FEBio on the sm_* cases of
    references/small_problems (tests/test_shell_materials.py).
    """

    # FE3FieldElasticSolidDomain::UpdateElementStress sets the velocity of a
    # material point in every analysis type, where the solid domain it
    # derives from does so in a dynamic step only (Term.static_velocity_update).
    # FE3FieldElasticShellDomain sets it only in a dynamic step.
    static_velocity_update = True

    def __init__(self, name, bound, X, emap, n_entries, model, device, element: str = "hex8", shell: bool = False):
        if bound.model.formulation != "uncoupled":
            raise ValueError("the three-field solid is for an uncoupled material")
        base = "elastic-shell" if shell else "elastic-solid"
        super().__init__(name, base, bound, X, emap, n_entries, model, device, element=element)
        self.febio_type = SHELL_TYPE if shell else TYPE
        if shell:
            self.static_velocity_update = False
        self._element_pass, self._point_pass, self._dilatational, self._point_pass_midpoint = _make_kernels(
            bound, self.nodes, self.points
        )
        self._midpoint_arrays = None  # work arrays of the midpoint rule, made when first needed
        E = self.count
        grad_on = dict(requires_grad=True, device=device)
        self.eJ = wp.zeros(E, dtype=wp.float64, **grad_on)
        self.ep = wp.zeros(E, dtype=wp.float64, **grad_on)
        self.V0 = wp.zeros(E, dtype=wp.float64, **grad_on)
        self.gbar = wp.zeros((E, self.nodes), dtype=vec3d, **grad_on)
        self.element_status = wp.zeros(E, dtype=wp.int32, device=device)
        # The augmented Lagrangian (`set_augmentation`): off, as FEBio's
        # default `laugon` 0, and then Lk stays 0.
        self.laugon = False
        self.atol, self.minaug, self.maxaug = 0.01, 0, 0
        self.Lk = wp.zeros(E, dtype=wp.float64, device=device)
        self._committed_Lk = np.zeros(E)

    def set_augmentation(self, laugon: bool, atol: float = 0.01, minaug: int = 0, maxaug: int = 0) -> None:
        """The settings of FE3FieldElasticSolidDomain (and of the shell
        domain): `laugon`, `atol`, `minaug`, `maxaug`, with FEBio's defaults."""
        self.laugon = bool(laugon)
        self.atol, self.minaug, self.maxaug = float(atol), int(minaug), int(maxaug)

    @property
    def augmenting(self) -> bool:
        """Only with `laugon` on does the domain take part in the
        augmentations (FEBio: DoAugmentations is entered for such a domain)."""
        return self.laugon

    def augment(self, state: State, naug: int) -> bool:
        """FE3FieldElasticSolidDomain::Augment, at the converged iterate of
        the last `update`: with L0 = Lk and L1 = Lk + k h(eJ) over the
        elements, converged when |(|L1| - |L0|) / |L1|| is below `atol`
        (0 when |L1| is at most 1e-10), not before `minaug` augmentations
        and always after `maxaug` when it is above 0. If not, Lk becomes L1
        and the caller iterates the step again."""
        if not self.laugon:
            return True
        k = float(self.live.numpy()[0][self.material.model.param_names.index("k")])
        L0 = self.Lk.numpy()
        L1 = L0 + k * np.log(self.eJ.numpy())
        n0, n1 = float(np.linalg.norm(L0)), float(np.linalg.norm(L1))
        change = abs((n1 - n0) / n1) if abs(n1) > 1e-10 else 0.0
        converged = change < self.atol
        if self.minaug > naug:
            converged = False
        if self.maxaug > 0 and self.maxaug <= naug:
            converged = True
        if not converged:
            self.Lk.assign(L1)
        return converged

    def commit(self, trial_history: Any) -> None:
        super().commit(trial_history)
        self._committed_Lk = self.Lk.numpy().copy()

    def begin_time_step(self) -> None:
        """Every attempt of a time step starts from the multipliers of the
        last converged one: a retry after a failure too (FEBio restores
        ELEM_DATA, Lk with it, from its dump)."""
        super().begin_time_step()
        self.Lk.assign(self._committed_Lk)

    def rollback(self) -> None:
        super().rollback()
        self.Lk.assign(self._committed_Lk)

    def restart_data(self) -> dict | None:
        data = super().restart_data()
        if not self.laugon:
            return data
        return {**(data or {}), "Lk": self._committed_Lk.copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        rest = None if data is None else {key: v for key, v in data.items() if key != "Lk"}
        super().set_restart_data(rest or None, state)
        self._committed_Lk = np.zeros(self.count) if data is None or "Lk" not in data else np.asarray(data["Lk"])
        self.Lk.assign(self._committed_Lk)

    def update(self, state: State) -> int:
        """Two passes: eJ = v / V and the pressure ep of each element, then sigma =
        dev(F) + ep 1 (FE3FieldElasticSolidDomain::UpdateElementStress; at alpha_f
        = 1/2 its energy-conserving stress) and the tangent of each point
        (ElementMaterialStiffness). Returns the largest status."""
        self.apply_curves(state.time)
        # Where FEBio evaluates the domain: the end of the time step, or
        # alpha_f x + (1 - alpha_f) x_n when alpha_f is below 1.
        u = state.domain_u
        wp.launch(
            self._element_pass,
            dim=self.count,
            inputs=[self.X, self.emap, u, self.dN, self.gw, self.live, self.Lk],
            outputs=[self.eJ, self.ep, self.V0, self.gbar, self.element_status],
            device=self.device,
        )
        if self._midpoint(state):
            self._update_midpoint(state)
        else:
            wp.launch(
                self._point_pass,
                dim=(self.count, self.points),
                inputs=[
                    self.X,
                    self.emap,
                    u,
                    self.dN,
                    self.gw,
                    self.live,
                    self.geom,
                    self.geometry_by_point,
                    self.ep,
                ],
                outputs=[self.sigma, self.c, self.grad, self.w, self.status],
                device=self.device,
            )
        if not self.count:
            return OK
        return max(int(self.status.numpy().max()), int(self.element_status.numpy().max()))

    def _update_midpoint(self, state: State) -> None:
        """The point data of a time step at alpha_f = 1/2. FEBio's eJt is
        the dilatation of the element at the end of the time step and its
        eJp that at the start (ELEM_DATA; PreSolveUpdate copies eJt to eJp
        in every time step, whatever alpha_f is), so both are taken from
        the two displacements by the element pass."""
        E = self.count
        if self._midpoint_arrays is None:
            opts = dict(device=self.device, requires_grad=True)
            self._midpoint_arrays = dict(
                eJt=wp.zeros(E, dtype=wp.float64, **opts),
                eJp=wp.zeros(E, dtype=wp.float64, **opts),
                ep=wp.zeros(E, dtype=wp.float64, **opts),
                V0=wp.zeros(E, dtype=wp.float64, **opts),
                gbar=wp.zeros((E, self.nodes), dtype=vec3d, **opts),
                status=wp.zeros(E, dtype=wp.int32, device=self.device),
            )
        work = self._midpoint_arrays
        for u, key in ((state.u, "eJt"), (state.u_previous, "eJp")):
            wp.launch(
                self._element_pass,
                dim=E,
                inputs=[self.X, self.emap, u, self.dN, self.gw, self.live, self.Lk],
                outputs=[work[key], work["ep"], work["V0"], work["gbar"], work["status"]],
                device=self.device,
            )
        wp.launch(
            self._point_pass_midpoint,
            dim=(E, self.points),
            inputs=[
                self.X,
                self.emap,
                state.u_alpha,
                state.u,
                state.u_previous,
                self.dN,
                self.gw,
                self.live,
                self.geom,
                self.geometry_by_point,
                self.ep,
                self.eJ,
                work["eJt"],
                work["eJp"],
                state.dt,
                int(state.energy_reference),
            ],
            outputs=[self.sigma, self.c, self.grad, self.w, self.status],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        tangent = super().linearize(state, history, exact)
        wp.launch(
            self._dilatational,
            dim=(self.count, self.nodes, self.nodes),
            # FEBio forms each g_a with a weight of alpha_f, so their product
            # has alpha_f squared; the derivative of the force has it once.
            inputs=[self.live, self.Lk, self.eJ, self.V0, self.gbar, state.alpha_f if exact else state.alpha_f**2],
            outputs=[self.vals],
            device=self.device,
        )
        return tangent

    def plot(self, variable: str, state: State | None = None) -> np.ndarray:
        """As the brick domain, and the two numbers of the element at the
        last update: "average dilatation" and "pressure", (E,)."""
        if variable == "average dilatation":
            return self.eJ.numpy().copy()
        if variable == "pressure":
            return self.ep.numpy().copy()
        return super().plot(variable, state)
