# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A beam whose cross section is integrated over fibers with a uniaxial law.

Design note: docs/design/nitinol.md, section 8.1, piece B1.

FEBio counterpart
    None for the section. The element is FEBio's `linear-beam`
    (elements/beam_domain.py, FEElasticBeamDomain): its kinematics, its
    rotation update, its internal force and its inertia are used as they
    are. FEBio's beam material is linear in the section strains,
    N = diag(G A1, G A2, E A) Gamma, M = diag(E I1, E I2, G (I1 + I2)) Kappa
    (FEElasticBeamMaterial). Here the axial force and the two bending
    moments come from a uniaxial law integrated over the section instead.

The section
    In the frame of the section (E1, E2 across, E3 along the beam), with
    g = Q^T Gamma and c = Q^T Kappa, a fiber at (y1, y2) has the axial strain

        eps = g3 + c1 y2 - c2 y1                 (plane sections)

    and with sigma(eps) of the law and the fiber's history, summed over the
    fibers with their areas w:

        N3 = sum w sigma,   M1 = sum w sigma y2,   M2 = -sum w sigma y1

    Shear and torsion stay FEBio's: N1 = G A1 g1, N2 = G A2 g2,
    M3 = G (I1 + I2) c3. That is the usual fiber beam: the wire of a frame
    works in bending and tension, and a law for shear is not in hand.

    The tangent of the section is the 3 x 3 matrix
    D = sum w E_t b b^T, b = (1, y2, -y1), which couples the axial force to
    the curvatures once the section is no longer symmetric in its state.
    FEBio's stiffness has no such coupling (its material has none); the
    terms it adds are, with c12 = R Q D12 Q^T R^T the spatial form of
    dN/dKappa and c21 its transpose, in the notation of beam_domain.py:

        ur += G_a G_b c12
        ru += G_a G_b c21
        rr += G_a H_b c21 S - H_a G_b S c12

    (from dt = c1 (du' + S dtheta) + c12 dtheta' and
    dm = c2 dtheta' + c21 (du' + S dtheta) in FEBio's linearization).

The fibers
    FEBio gives a beam its section as A, I1, I2 and no shape. The fibers
    are placed so that those three numbers are theirs exactly, whatever the
    shape: a rule over a unit shape (xi, eta, omega) with sum omega = 1 and
    sum omega xi^2 = sum omega eta^2 = 1 is scaled as

        y1 = sqrt(I2 / A) xi,   y2 = sqrt(I1 / A) eta,   w = A omega

    so that sum w = A, sum w y2^2 = I1, sum w y1^2 = I2, with no first or
    product moment. With a linear law the section is then FEBio's to
    round-off, for any number of fibers. The shape matters once the law is
    not linear: "round" (a wire: Gauss points in r^2 on rings of equally
    spaced angles) or "rectangular" (a strut: a Gauss rule in each
    direction).

History
    One state vector of the law per fiber, committed and trial
    (materials/uniaxial.py). `update` reads the committed array and writes
    the trial one; a converged time step makes the trial the committed one
    (`commit`), a time step that is cut leaves it. The restart record
    carries it beside the rotations of the points.

Not built
    Gradients: FEBio's beam is not ready for the adjoint (its point
    rotations depend on the iterates, docs/design/beams.md, section 6), so
    this is a forward piece. The loop over the fibers carries sums, which a
    tape does not follow through a loop that is not unrolled: the form with
    gradients is the fiber section of the invariant beam
    (elements/invariant_beam_domain.py, piece B3), one launch over fibers.
    A law for shear or torsion. A warping function.
"""

# No `from __future__ import annotations` here: the update kernel is built in a
# closure and Warp evaluates its annotations (pvec, svec) when it is made.
from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State
from ..materials.status import NON_FINITE, OK
from ..materials.uniaxial import UniaxialModel
from . import beam_domain
from .beam_domain import POINTS, BeamDomain

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d

SHAPES = ("round", "rectangular")


def section_rule(shape: str, count: int) -> tuple:
    """(xi, eta, omega) of a rule over a unit shape, with sum omega = 1 and
    sum omega xi^2 = sum omega eta^2 = 1, no first moment and no product
    moment.

    shape: "round" or "rectangular". count: Gauss points along the radius
    (in r^2) for "round", with 4 count angles on each ring; Gauss points in
    each direction for "rectangular".
    """
    if shape not in SHAPES:
        raise ValueError(f"section shape must be one of {SHAPES}, not {shape!r}")
    if count < 1 or (shape == "rectangular" and count < 2):
        raise ValueError("a section needs at least one ring of points, or two points in each direction")
    nodes, weights = np.polynomial.legendre.leggauss(count)
    if shape == "rectangular":
        # On [-1, 1]^2 the mean of xi^2 is 1/3.
        xi, eta = np.meshgrid(np.sqrt(3.0) * nodes, np.sqrt(3.0) * nodes, indexing="ij")
        omega = np.outer(weights, weights) / 4.0
        return xi.reshape(-1), eta.reshape(-1), omega.reshape(-1)
    # A disc: Gauss in s = r^2 on [0, 1] (equal areas for equal weights),
    # and equally spaced angles, which integrate the second moments exactly
    # from three angles on. On the unit disc the mean of xi^2 is 1/4.
    s = 0.5 * (nodes + 1.0)
    angles = 4 * count
    theta = (np.arange(angles) + 0.5) * (2.0 * np.pi / angles)
    r = 2.0 * np.sqrt(s)
    xi = np.outer(r, np.cos(theta))
    eta = np.outer(r, np.sin(theta))
    omega = np.outer(0.5 * weights, np.full(angles, 1.0 / angles))
    return xi.reshape(-1), eta.reshape(-1), omega.reshape(-1)


_KERNELS = {}


def _make_update(model: UniaxialModel):
    """The update kernel of the points for one uniaxial law."""
    if model in _KERNELS:
        return _KERNELS[model]
    law = model.update
    pvec = model.param_vector(f64)
    svec = model.state_vector(f64)

    def update(
        nodes: int,
        fibers: int,
        emap: wp.array2d(dtype=wp.int32),
        Hr: wp.array2d(dtype=f64),
        L0: wp.array(dtype=f64),
        Q: wp.array(dtype=mat33d),
        X: wp.array2d(dtype=vec3d),
        u: wp.array(dtype=vec3d),
        params: wp.array(dtype=f64),  # FEBio's beam parameters
        law_params: wp.array(dtype=pvec),
        y1: wp.array(dtype=f64),  # (F,) fiber positions along E1
        y2: wp.array(dtype=f64),  # (F,) along E2
        area: wp.array(dtype=f64),  # (F,)
        R: wp.array2d(dtype=mat33d),
        k: wp.array2d(dtype=vec3d),
        committed: wp.array2d(dtype=svec),  # (E, POINTS F)
        G0: wp.array2d(dtype=vec3d),
        Gamma: wp.array2d(dtype=vec3d),
        Kappa: wp.array2d(dtype=vec3d),
        t: wp.array2d(dtype=vec3d),
        m: wp.array2d(dtype=vec3d),
        D: wp.array2d(dtype=mat33d),  # (E, POINTS) tangent of (N3, M1, M2) to (g3, c1, c2)
        trial: wp.array2d(dtype=svec),
    ):
        """Points of one element: strains and shear and torsion as in
        FEElasticBeamDomain::UpdateElement; N3, M1 and M2 summed over the
        fibers from `committed` (module docstring, "The section"). `trial` is
        the fibers' new history, D the tangent of (N3, M1, M2)."""
        e = wp.tid()
        J = f64(0.5) * L0[e]
        Qe = Q[e]
        E3 = vec3d(Qe[0, 2], Qe[1, 2], Qe[2, 2])
        Qt = wp.transpose(Qe)
        for q in range(POINTS):
            g0 = vec3d()
            for a in range(nodes):
                g0 += (Hr[q, a] / J) * (X[e, a] + u[emap[e, a]])
            G0[e, q] = g0
            Rq = R[e, q]
            Rt = wp.transpose(Rq)
            gamma = Rt * g0 - E3
            kappa = Rt * k[e, q]
            g = Qt * gamma
            c = Qt * kappa
            N3 = f64(0.0)
            M1 = f64(0.0)
            M2 = f64(0.0)
            d = mat33d()
            for f in range(fibers):
                b = vec3d(f64(1.0), y2[f], -y1[f])
                strain = g[2] + c[0] * b[1] + c[1] * b[2]
                row = q * fibers + f
                s, Et, new_state = law(strain, law_params[0], committed[e, row])
                trial[e, row] = new_state
                ws = area[f] * s
                N3 += ws
                M1 += ws * b[1]
                M2 += ws * b[2]
                d += (area[f] * Et) * wp.outer(b, b)
            # Shear and torsion: FEBio's. p: density, E, G, A, A1, A2, I1, I2.
            N = Qe * vec3d(params[2] * params[4] * g[0], params[2] * params[5] * g[1], N3)
            M = Qe * vec3d(M1, M2, params[2] * (params[6] + params[7]) * c[2])
            Gamma[e, q] = gamma
            Kappa[e, q] = kappa
            t[e, q] = Rq * N
            m[e, q] = Rq * M
            D[e, q] = d

    kernel = wp.kernel(update, module="unique")
    _KERNELS[model] = kernel
    return kernel


@wp.kernel
def _stiffness(
    nodes: int,
    H: wp.array2d(dtype=f64),
    Hr: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    params: wp.array(dtype=f64),
    R: wp.array2d(dtype=mat33d),
    G0: wp.array2d(dtype=vec3d),
    t: wp.array2d(dtype=vec3d),
    m: wp.array2d(dtype=vec3d),
    D: wp.array2d(dtype=mat33d),
    vals: wp.array(dtype=mat33d),
):
    """FEBio's ElementStiffnessMatrix (beam_domain._stiffness) with the
    tangent of the fiber section in place of E A, E I1 and E I2, and the
    coupling of the axial force to the curvatures (the module docstring).

    As in beam_domain._stiffness, each of the element's own blocks is summed
    over the integration points in local matrices, in the order of the
    points, and assigned once (Warp's deterministic mode)."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    width = 2 * nodes
    base = e * width * width
    one = wp.identity(n=3, dtype=f64)
    zero = f64(0.0)
    for a in range(nodes):
        for b in range(nodes):
            Kuu = mat33d()
            Kur = mat33d()
            Kru = mat33d()
            Krr = mat33d()
            for q in range(POINTS):
                wJ = J
                RQ = R[e, q] * Q[e]
                RQt = wp.transpose(RQ)
                d = D[e, q]
                D1 = wp.diag(vec3d(params[2] * params[4], params[2] * params[5], d[0, 0]))
                D2 = mat33d(
                    d[1, 1], d[1, 2], zero, d[2, 1], d[2, 2], zero, zero, zero, params[2] * (params[6] + params[7])
                )
                # dN/dKappa in the frame of the section: only the axial force.
                D12 = mat33d(zero, zero, zero, zero, zero, zero, d[0, 1], d[0, 2], zero)
                c1 = RQ * D1 * RQt
                c2 = RQ * D2 * RQt
                c12 = RQ * D12 * RQt
                c21 = wp.transpose(c12)
                S = wp.skew(G0[e, q])
                St = wp.skew(t[e, q])
                Sm = wp.skew(m[e, q])
                P = wp.outer(t[e, q], G0[e, q]) - wp.dot(t[e, q], G0[e, q]) * one
                Ga = Hr[q, a] / J
                Ha = H[q, a]
                Gb = Hr[q, b] / J
                Hb = H[q, b]
                uu = (Ga * Gb) * c1
                ur = (Ga * Hb) * (c1 * S) - (Ga * Hb) * St + (Ga * Gb) * c12
                ru = -(Ha * Gb) * (S * c1) + (Ha * Gb) * St + (Ga * Gb) * c21
                rr = -(Ha * Hb) * (S * c1 * S) + (Ga * Gb) * c2 + (Ha * Hb) * P - (Ga * Hb) * Sm
                rr += (Ga * Hb) * (c21 * S) - (Ha * Gb) * (S * c12)
                Kuu += wJ * uu
                Kur += wJ * ur
                Kru += wJ * ru
                Krr += wJ * rr
            vals[base + a * width + b] = Kuu
            vals[base + a * width + nodes + b] = Kur
            vals[base + (nodes + a) * width + b] = Kru
            vals[base + (nodes + a) * width + nodes + b] = Krr


class FiberBeamDomain(BeamDomain):
    """FEBio's `linear-beam` element with a fiber-integrated section.

    Args:
        name, element_type, X, displacement_entries, rotation_entries,
        params, n_entries, device: As for `BeamDomain`. Of `params`, E is
            not read by the section (the law has its own modulus); G, A1,
            A2 give the shear and I1 + I2 the torsion, as in FEBio.
        law: The uniaxial law of the fibers.
        law_params: Its parameters, in the order of `law.param_names`.
        shape: "round" or "rectangular" (`section_rule`).
        points: The size of the rule (`section_rule`).
    """

    def __init__(
        self,
        name,
        element_type,
        X,
        displacement_entries,
        rotation_entries,
        params,
        n_entries,
        device,
        law: UniaxialModel,
        law_params,
        shape: str = "round",
        points: int = 4,
    ):
        super().__init__(name, element_type, X, displacement_entries, rotation_entries, params, n_entries, device)
        self.law = law
        self.shape = shape
        values = dict(zip(beam_domain.PARAMETERS, np.asarray(params, dtype=np.float64), strict=True))
        A, I1, I2 = values["A"], values["I1"], values["I2"]
        if not (A > 0.0 and I1 > 0.0 and I2 > 0.0):
            raise ValueError(f"{name}: a fiber section needs A, I1 and I2 positive")
        xi, eta, omega = section_rule(shape, points)
        dev = dict(device=device)
        #: Fiber positions in the section and their areas, on the host.
        self.fiber_y1, self.fiber_y2, self.fiber_area = np.sqrt(I2 / A) * xi, np.sqrt(I1 / A) * eta, A * omega
        self.fibers = F = len(omega)
        self._y1 = wp.array(self.fiber_y1, dtype=f64, **dev)
        self._y2 = wp.array(self.fiber_y2, dtype=f64, **dev)
        self._area = wp.array(self.fiber_area, dtype=f64, **dev)
        self.law_params = wp.array([np.asarray(law_params, dtype=np.float64)], dtype=law.param_vector(f64), **dev)
        self._svec = law.state_vector(f64)
        self._virgin = np.tile(np.asarray(law.initial_state, dtype=np.float64), (self.count, POINTS * F, 1))
        #: (E, POINTS F) state of the fibers at the last converged time step
        #: and of the last update; row q F + f.
        self.fiber_committed = wp.array(self._virgin, dtype=self._svec, **dev)
        self.fiber_trial = wp.array(self._virgin, dtype=self._svec, **dev)
        self.D = wp.zeros((self.count, POINTS), dtype=mat33d, **dev)
        self._fiber_update = _make_update(law)

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """Strains, resultants, section tangent and trial history of every point
        at state.u, from the committed history. NON_FINITE if a resultant is not
        finite, else OK. The rotations are those of `incremental_update`."""
        wp.launch(
            self._fiber_update,
            dim=self.count,
            inputs=[
                self.nodes,
                self.fibers,
                self.emap,
                self.Hr,
                self.L0,
                self.Q,
                self.X,
                state.u,
                self.params,
                self.law_params,
                self._y1,
                self._y2,
                self._area,
                self.R,
                self.k,
                self.fiber_committed,
            ],
            outputs=[self.G0, self.Gamma, self.Kappa, self.t, self.m, self.D, self.fiber_trial],
            device=self.device,
        )
        self._bad.zero_()
        wp.launch(
            beam_domain._all_finite,
            dim=(self.count, POINTS),
            inputs=[self.t, self.m],
            outputs=[self._bad],
            device=self.device,
        )
        return OK if int(self._bad.numpy()[0]) == 0 else NON_FINITE

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        wp.launch(
            _stiffness,
            dim=self.count,
            inputs=[self.nodes, self.H, self.Hr, self.L0, self.Q, self.params, self.R, self.G0, self.t, self.m, self.D],
            outputs=[self.vals],
            device=self.device,
        )
        if self._inertial(state) and state.dt > 0.0:
            ti = self.system.time_integration
            self._add_inertial_stiffness(state.v, state.a, 1.0 / (ti.beta * state.dt**2), state.dt * ti.gamma)
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def commit(self, trial_history: Any) -> None:
        super().commit(trial_history)
        # The trial array becomes the committed one; the old committed
        # array is written by the next update.
        self.fiber_committed, self.fiber_trial = self.fiber_trial, self.fiber_committed

    def restart_data(self) -> dict | None:
        data = super().restart_data()
        data["fibers"] = self.fiber_committed.numpy().copy()
        return data

    def set_restart_data(self, data: dict | None, state: State) -> None:
        super().set_restart_data(data, state)
        fibers = self._virgin if data is None else np.asarray(data["fibers"], dtype=np.float64)
        self.fiber_committed.assign(fibers.reshape(self._virgin.shape))

    # -- beyond Term ---------------------------------------------------------

    def fiber_state(self) -> np.ndarray:
        """The state of every fiber at the last converged time step,
        (E, POINTS, F, state size), on the host."""
        return self.fiber_committed.numpy().reshape(self.count, POINTS, self.fibers, -1).copy()
