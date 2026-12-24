# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Smooth measures of contact, for objectives (coaptation of valve leaflets).

Design note: docs/design/contact_in_run.md, section 6.

FEBio counterpart
    The surface data "contact area" of FEContactPotential (the rule of Wu et
    al. 2022): the area of the integration points whose contact traction is
    not zero, from current areas, per surface. The "reference contact area"
    kept here is the same rule with the reference areas of the points,
    summed over both surfaces (ContactPotentialInRun.results). Either is a sum of step functions of the state, so its derivative
    with respect to anything is zero almost everywhere, and an optimizer
    cannot use it. FEBio has no counterpart of the measures below; they are
    additions (docs/design/beyond_febio.md, A9).

The measures, each a scalar function of the displacements through the
contact points and the pair list of the state:

    "contact energy"     E_c, the energy of the contact potential.
    "contact force"      sum over pairs of the magnitude of the pair force,
                         w_i w_j |phi'(r_ij)|: the force the contact carries,
                         counted pair by pair. For two flat surfaces pressed
                         together it is somewhat above the resultant, since
                         the pair directions are spread about the normal.
    "soft contact area"  sum over points of a_i t_i^2 / (t_0^2 + t_i^2), with
                         t_i = |f_i| / w_i the magnitude of the point's
                         contact traction (FEBio's "contact pressure") and
                         t_0 a traction scale. A point counts in full where
                         its traction is well above t_0, by half at t_0, and
                         not at all without contact. As t_0 goes to zero it
                         becomes the reference contact area. t_0 decides what
                         counts as contact and is to be reported with the
                         result (a fraction of the transvalvular pressure is
                         the natural choice for a valve).

Smoothness
    With the smooth tier of the law (contact/in_run.py: reference weights,
    no normal test) a pair enters and leaves the list at zero force and zero
    stiffness. The energy is then twice, and the other two once,
    continuously differentiable in the displacements, pair changes included.
    With FEBio's form of the law the weights follow the current
    configuration and are not differentiated, and the normal test switches
    pairs at a nonzero force: the values are available, the gradients are
    refused.

    All three are zero, with zero gradient, as long as nothing is in
    contact. An objective for a valve that starts open needs a term with a
    gradient before contact starts (a distance-based one; piece 7b of
    docs/design/contact_in_run.md, section 10: not built).

How Warp is used
    The forward kernels of the potential are recorded on a `wp.Tape` (the
    pair kernel, and the interpolation from nodes to points); one reverse
    pass gives the derivative with respect to the displacements. The pair
    list is selected before the tape starts and is not differentiated.
"""

from __future__ import annotations

import warnings

import numpy as np
import warp as wp

from ..assembly.system import State
from .in_run import ContactPotentialInRun, _positions
from .potential import g_force, pair_energy_force
from .search import interpolate_points

f64 = wp.float64
vec3d = wp.vec3d

MEASURES = ("contact energy", "contact force", "soft contact area")


@wp.kernel
def _pair_force_sum(
    pairs: wp.array(dtype=wp.vec2i),
    n_pairs: wp.array(dtype=int),
    pair_on: wp.array(dtype=int),
    pts: wp.array(dtype=vec3d),
    weight: wp.array(dtype=f64),
    radius: wp.array(dtype=f64),
    body: wp.array(dtype=int),
    pair_class: wp.array2d(dtype=int),
    kcs: wp.array(dtype=f64),
    p: wp.array(dtype=f64),
    s_in: wp.array(dtype=f64),
    c1: wp.array(dtype=f64),
    c2: wp.array(dtype=f64),
    r_out: wp.array(dtype=f64),
    total: wp.array(dtype=f64),
):
    """total += w_i w_j |phi'(r_ij)| over the pairs (the same law and the same
    guards as pair_energy_force of contact/potential.py)."""
    k = wp.tid()
    if k >= n_pairs[0]:
        return
    i = pairs[k][0]
    j = pairs[k][1]
    c = pair_class[body[i], body[j]]
    r = wp.length(pts[j] - pts[i]) - radius[i] - radius[j]
    s = r / r_out[c]
    if s >= f64(1.0) or r <= f64(0.0) or pair_on[k] == 0:
        return
    wp.atomic_add(total, 0, f64(pair_on[k]) * weight[i] * weight[j] * kcs[c] * g_force(s, p[c], s_in[c], c1[c], c2[c]))


@wp.kernel
def _soft_area(
    f_pts: wp.array(dtype=vec3d),
    weight: wp.array(dtype=f64),
    area: wp.array(dtype=f64),
    t0_squared: f64,
    total: wp.array(dtype=f64),
):
    """total += a_i t_i^2 / (t_0^2 + t_i^2), t_i = |f_i| / w_i. Written in the
    square of the traction, so it is smooth where the traction is zero."""
    i = wp.tid()
    if weight[i] <= f64(0.0):
        return
    t2 = wp.dot(f_pts[i], f_pts[i]) / (weight[i] * weight[i])
    wp.atomic_add(total, 0, area[i] * t2 / (t0_squared + t2))


class CoaptationMeasures:
    """The smooth contact measures of one interface of a system.

    Args:
        term: The contact term (`ContactPotentialInRun`) of the system.
        traction_scale: t_0 of the soft contact area, in the units of stress
            of the input.
    """

    def __init__(self, term: ContactPotentialInRun, traction_scale: float):
        if traction_scale <= 0.0:
            raise ValueError("traction_scale must be positive")
        self.term = term
        self.traction_scale = float(traction_scale)
        device = term.device
        self._area = wp.array(term.potential.points.area, dtype=f64, device=device)
        self._force = wp.zeros(1, dtype=f64, device=device, requires_grad=True)
        self._soft = wp.zeros(1, dtype=f64, device=device, requires_grad=True)

    @property
    def direct_parameters(self) -> tuple:
        """Names, as in `system.parameters()`, of the parameters the measures
        depend on directly and not only through the displacements. The
        adjoint gradient with respect to these is incomplete."""
        return (f"{self.term.name}.kc",)

    @property
    def differentiable(self) -> bool:
        """Whether the gradients are those of the values (the smooth tier)."""
        return self.term.tier == "smooth"

    def _evaluate(self, u: np.ndarray, gradient_of: str | None):
        """(values, gradient): the three measures at the displacements u, by
        name, and dJ/du of the one named in `gradient_of`, or None. The
        gradient is one reverse pass with the pair list held; the direct part
        dJ/d(kc) is not computed (`direct_parameters`)."""
        term, pot = self.term, self.term.potential
        s, device = pot.search, term.device
        if gradient_of is not None and not self.differentiable:
            raise ValueError(
                "gradients of the contact measures need the smooth form of the law "
                '(the type "smooth contact potential" in the input, or build_system(model, contact="smooth"), '
                "which the preset of this code includes): "
                "with FEBio's form of the law the normal test switches pairs, and through 4.13.0 "
                '(contact="febio-4.13") the weights are not differentiated either'
            )
        if gradient_of is not None and gradient_of not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}, got {gradient_of!r}")
        u_dev = wp.array(np.asarray(u, dtype=np.float64), dtype=vec3d, device=device, requires_grad=True)
        x = wp.zeros(term.n, dtype=vec3d, device=device, requires_grad=True)
        # Selection first, outside the tape: positions, then the pair search.
        wp.launch(_positions, dim=term.n, inputs=[term.X, u_dev], outputs=[x], device=device)
        term.select(x)
        pot.energy.zero_()
        pot.f_pts.zero_()
        self._force.zero_()
        self._soft.zero_()
        tape = wp.Tape()
        with tape:
            wp.launch(_positions, dim=term.n, inputs=[term.X, u_dev], outputs=[x], device=device)
            if pot.weight_mode == "current":
                s.update_points(x)  # FEBio's form: current weights (values only)
            else:
                wp.launch(
                    interpolate_points, dim=s.n_pts, inputs=[x, s.pt_nodes, s.pt_w], outputs=[s.pts], device=device
                )
            args = pot._pair_args()
            wp.launch(
                pair_energy_force, dim=s.launch_dim(), inputs=args, outputs=[pot.energy, pot.f_pts], device=device
            )
            wp.launch(_pair_force_sum, dim=s.launch_dim(), inputs=args, outputs=[self._force], device=device)
            wp.launch(
                _soft_area,
                dim=s.n_pts,
                inputs=[pot.f_pts, pot.point_weights(), self._area, f64(self.traction_scale**2)],
                outputs=[self._soft],
                device=device,
            )
        arrays = dict(zip(MEASURES, (pot.energy, self._force, self._soft)))
        values = {name: float(a.numpy()[0]) for name, a in arrays.items()}
        gradient = None
        if gradient_of is not None:
            tape.backward(arrays[gradient_of])
            gradient = u_dev.grad.numpy().copy()
        tape.zero()
        return values, gradient

    def values(self, state: State | np.ndarray) -> dict:
        """The three measures at a state, with the reference contact area
        (the step function the soft area replaces: FEBio's rule with
        reference areas, over both surfaces) beside them for reference."""
        u = state.u.numpy() if isinstance(state, State) else state
        values, _ = self._evaluate(u, None)
        values["reference contact area"] = self.term.potential.contact_area() if self.term.pairs else 0.0
        values["pairs"] = self.term.pairs
        return values

    def output(self, measure: str):
        """`output(u) -> (J, dJ/du)` for one measure, in the form the adjoint
        takes (sensitivity/adjoint.py, sensitivity/check.py): u and dJ/du are
        host arrays with one row per entry of the field table."""
        if measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")
        # The measures read the contact tractions, which are proportional to
        # kc. The adjoint has only the part of d(measure)/d(kc) that goes
        # through the solution, not the direct part, so its entry for kc of
        # this interface is wrong. It is said here, where the output is made,
        # because the adjoint takes dJ/du as an array and cannot know.
        warnings.warn(
            f"the adjoint gradient of {measure!r} with respect to {self.direct_parameters[0]!r} lacks the direct "
            "part dJ/d(kc) and is not to be used; the gradients with respect to the other parameters are complete",
            stacklevel=2,
        )

        def output(u):
            values, gradient = self._evaluate(u, measure)
            return values[measure], gradient

        output.direct_parameters = self.direct_parameters
        return output


def coaptation_measures(system, traction_scale: float, interface: str | None = None) -> CoaptationMeasures:
    """The measures of a system's contact interface (the only one, or the one
    named). An interface declared in an analysis step counts in whatever step
    the system is at: `system.terms` holds only the terms of the current
    step."""
    terms = [t for t in system.all_terms if isinstance(t, ContactPotentialInRun)]
    if interface is not None:
        terms = [t for t in terms if t.name == interface]
    if len(terms) != 1:
        raise ValueError(f"expected one contact interface, found {len(terms)}; name one with `interface`")
    return CoaptationMeasures(terms[0], traction_scale)
