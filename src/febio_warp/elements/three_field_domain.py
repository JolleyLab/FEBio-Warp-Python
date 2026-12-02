# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's three-field solid, "three-field-solid", on hex8 and penta6.

TEMPLATE (device foundations, November 2026). Design note:
docs/design/elements.md, sections 5 and 6.

FEBio counterpart
    FE3FieldElasticSolidDomain, which FESolidDomainFactory chooses for an
    uncoupled material on hex8, penta6 and pyra5 (not on tet4), unless the
    input says otherwise.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FE3FieldElasticSolidDomain.cpp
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
    All of the above, for alpha_f = 1 and without augmentation.

How it is built
    A subclass of the brick domain (elements/brick_domain.py), which gives
    the element tables for hex8 and penta6, the internal force, the material
    and geometric stiffness, the mass and the outputs. Two passes replace
    its update: a kernel over the elements for eJ, ep, V and the vectors
    g_a, then a kernel over the points that reads ep. A third kernel adds
    the dilatational blocks, which are blocks the domain already has: the
    pattern does not change. The bulk modulus k is one of the material's
    parameters, so the tape passes through all three.

Not implemented, and refused
    The augmented Lagrangian (`laugon` 1 on the domain: the run path has no
    augmentation loop), and alpha_f below 1.
"""

# No `from __future__ import annotations` here: Warp evaluates the annotations
# of the kernels built in the closure below (pvec, gvec) when they are made.
from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State
from ..materials.status import NEGATIVE_JACOBIAN, NON_FINITE, OK
from ..materials.volumetric import make_volumetric
from .brick_domain import BrickDomain, mat66d

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "three-field-solid"
#: Element shapes FEBio runs an uncoupled material on as three-field by
#: default (FESolidDomainFactory), of those this code has.
ELEMENTS = ("hex8", "penta6")
#: Settings of the domain record that are read. All four belong to the
#: augmented Lagrangian, which must be off.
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
    _, dU, d2U = make_volumetric(dict(bound.model.options)["pressure_model"])
    K_INDEX = bound.model.param_names.index("k")  # the bulk modulus
    NODES = nodes
    POINTS = points
    Cp = wp.constant(mat66d(_pressure_tangent()))

    def element_pass(
        X: wp.array2d(dtype=vec3d),
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),
        gw: wp.array(dtype=wp.float64),
        params: wp.array(dtype=pvec),
        eJ: wp.array(dtype=wp.float64),  # (E,) average dilatation
        ep: wp.array(dtype=wp.float64),  # (E,) pressure U'(eJ)
        V0: wp.array(dtype=wp.float64),  # (E,) reference volume
        gbar: wp.array2d(dtype=vec3d),  # (E, nodes) integral of grad N_a dv
        status: wp.array(dtype=wp.int32),  # (E,)
    ):
        """eJ = v / V and ep = U'(eJ) of one element, and the derivative of
        its current volume with respect to its node positions."""
        e = wp.tid()
        v = wp.float64(0.0)
        V = wp.float64(0.0)
        bad = int(0)
        for a in range(NODES):
            gbar[e, a] = vec3d()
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
                    gbar[e, i] = gbar[e, i] + (detJt * gw[q]) * (JtiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2]))
            else:
                bad = 1
        if bad == 1 or V <= wp.float64(0.0):
            status[e] = wp.static(NEGATIVE_JACOBIAN)
            eJ[e] = wp.float64(1.0)
            ep[e] = wp.float64(0.0)
            V0[e] = wp.float64(1.0)
            return
        status[e] = wp.static(OK)
        V0[e] = V
        eJ[e] = v / V
        ep[e] = dU(v / V, params[0][K_INDEX])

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
        eJ: wp.array(dtype=wp.float64),
        V0: wp.array(dtype=wp.float64),
        gbar: wp.array2d(dtype=vec3d),
        vals: wp.array(dtype=mat33d),
    ):
        """vals += (U''(eJ) / V) g_i (x) g_j: ElementDilatationalStiffness.
        Not taped: the tangent is not differentiated."""
        e, i, j = wp.tid()
        k = d2U(eJ[e], params[0][K_INDEX]) / V0[e]
        t = (e * NODES + i) * NODES + j
        vals[t] = vals[t] + k * wp.outer(gbar[e, i], gbar[e, j])

    kernels = tuple(wp.kernel(f, module="unique") for f in (element_pass, point_pass, dilatational))
    _KERNELS[key] = kernels
    return kernels


class ThreeFieldDomain(BrickDomain):
    """FEBio "three-field-solid" on hex8 or penta6, with an uncoupled material."""

    def __init__(self, name, bound, X, emap, n_entries, model, device, element: str = "hex8"):
        if bound.model.formulation != "uncoupled":
            raise ValueError("the three-field solid is for an uncoupled material")
        super().__init__(name, "elastic-solid", bound, X, emap, n_entries, model, device, element=element)
        self.febio_type = TYPE
        self._element_pass, self._point_pass, self._dilatational = _make_kernels(bound, self.nodes, self.points)
        E = self.count
        grad_on = dict(requires_grad=True, device=device)
        self.eJ = wp.zeros(E, dtype=wp.float64, **grad_on)
        self.ep = wp.zeros(E, dtype=wp.float64, **grad_on)
        self.V0 = wp.zeros(E, dtype=wp.float64, **grad_on)
        self.gbar = wp.zeros((E, self.nodes), dtype=vec3d, **grad_on)
        self.element_status = wp.zeros(E, dtype=wp.int32, device=device)

    def update(self, state: State) -> int:
        if self.material.time_dependent:
            self.set_parameters(self.material.param_values(state.time))
        wp.launch(
            self._element_pass,
            dim=self.count,
            inputs=[self.X, self.emap, state.u, self.dN, self.gw, self.params],
            outputs=[self.eJ, self.ep, self.V0, self.gbar, self.element_status],
            device=self.device,
        )
        wp.launch(
            self._point_pass,
            dim=(self.count, self.points),
            inputs=[
                self.X,
                self.emap,
                state.u,
                self.dN,
                self.gw,
                self.params,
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

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        tangent = super().linearize(state, history, exact)
        wp.launch(
            self._dilatational,
            dim=(self.count, self.nodes, self.nodes),
            inputs=[self.params, self.eJ, self.V0, self.gbar],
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
