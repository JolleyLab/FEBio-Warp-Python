# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients with respect to a patch's flat template, on the prestrain route.

Design notes: docs/design/patch_planning.md, section 6, X5;
docs/design/sensitivity.md, section 16.

FEBio counterpart: none. FEBio reads the prestrain gradient F0 of
"prestrain elastic" as an element map and has no gradient with respect to it
or to the template it comes from (docs/design/beyond_febio.md, A26).

The setting
    A patch is cut from a flat sheet, the template T (two coordinates per
    node), and sewn to a planned surface. On the prestrain route the mesh is
    the planned surface and each tri3 `elastic-shell` element carries

        F0 = S T_e^-1,   S = [s1 s2 n] of the surface, T_e = [t1 t2 e3]

    (materials/template_prestrain.py), so the stress-free state of every
    element is its template triangle. The planner's unknown is T.

The gradient
    For an output J of a converged static state u,

        dJ/dF0 = (direct) dJ/dF0 + lambda . dR/dF0,   K^T lambda = dJ/du
        dJ/dT  = (dF0/dT)^T dJ/dF0

    The second line is the adjoint of sensitivity/adjoint.py with F0 a
    parameter array of the part (`BrickDomain.prestrain_as_parameter`); the
    third is the reverse pass of the Warp kernel that makes F0
    (`template_prestrain_kernel`), whose closed form is dF0 = -F0 dT_e
    T_e^-1. The direct part is that of an output that reads the stress
    (`stress_measure`), taken by one reverse pass of the part's update at
    the state, as sensitivity/chord_tension.py does for a truss.

What is held fixed
    The surface the F0 is measured on, and the mesh. On the midsurface
    convention the surface is the planned one and
    the mesh's nodes are placed h / 2 from it along FEBio's directors; both
    are fixed data here, independent of T. The state differentiated is the
    one given: the cases this is built for are static, hyperelastic and
    without history, so the adjoint at a converged state is the gradient of
    the whole load ramp to it. That is an assumption, checked by central
    differences of whole runs (tests/test_template_gradient.py).

Free directions
    A translation of the template in its plane and a rotation in its plane
    change F0 to F0 R^T (R the rotation, about e3), which leaves F0 F0^T and
    so the stress of an isotropic child unchanged: the gradient contracted
    with those three directions is zero. `rigid_directions` gives them; the
    checks use them in every case.

Not built here
    A strain energy objective: FEBio's `element strain energy` of a
    "prestrain elastic" part is zero (brick_domain.py, ZERO_ENERGY_TYPES),
    and this code writes what FEBio does; a nonzero prestrain energy would
    need its own name. The sewing route, shell thickness, fiber axes carried
    with the template, and an optimiser are not in this module.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import warp as wp

from ..analysis.dynamics import interpolate
from ..assembly.system import State, System
from ..materials.template_prestrain import check_triangles, template_prestrain_kernel
from .adjoint import hold_corrections, leaves_corrections, parameter_gradient, step_of
from .over_steps import check_configuration

vec2d = wp.vec2d
vec3d = wp.vec3d
mat33d = wp.mat33d


@wp.kernel
def _projected_stress(
    sigma: wp.array2d(dtype=mat33d),  # (E, Q) Cauchy stress at the integration points
    weights: wp.array(dtype=mat33d),  # (E,) A_e
    total: wp.array(dtype=wp.float64),  # (1,) out: sum_e mean_q A_e : sigma_eq
):
    e, q = wp.tid()
    Q = wp.float64(sigma.shape[1])
    wp.atomic_add(total, 0, wp.ddot(weights[e], sigma[e, q]) / Q)


def _domain(system: System, part: str):
    for term in system.all_terms:
        if term.name == part and hasattr(term, "prestrain_as_parameter"):
            return term
    names = sorted(t.name for t in system.all_terms if hasattr(t, "prestrain_as_parameter"))
    raise KeyError(f"no solid or shell part {part!r} in this system; it has {names}")


@leaves_corrections
def stress_measure(system: System, state: State, part: str, weights) -> float:
    """J = sum_e mean_q A_e : sigma_eq over one part at `state`.

    The mean over the integration points is the element stress FEBio logs
    (`element_data` "sx;...", the average of the points). With A_e = c a a^T
    for a unit vector a per element, J is a weighted sum of the normal
    stress along a: the mean hoop stress of a cylinder (c = 1 / E, a along
    the circle), the meridional force of a cap's rim (c = h / n_rim on the
    elements that touch the rim, a along the meridian).

    Args:
        system: A system from `build_system`.
        state: A converged State.
        part: The name of a solid or shell part.
        weights: (E, 3, 3) A_e, one per element of the part, in its order.
    """
    domain = _domain(system, part)
    check_configuration(system, state)
    A = wp.array(np.asarray(weights, dtype=np.float64), dtype=mat33d, device=system.device)
    total = wp.zeros(1, dtype=wp.float64, device=system.device)
    hold_corrections(system, state)
    domain.update(state)
    wp.launch(
        _projected_stress,
        dim=(domain.count, domain.points),
        inputs=[domain.sigma, A],
        outputs=[total],
        device=system.device,
    )
    return float(total.numpy()[0])


@leaves_corrections
def stress_measure_gradient(system: System, state: State, part: str, weights, before: State | None = None):
    """`stress_measure` and its two partial derivatives at `state`.

    Returns (J, dJ_du, direct): dJ_du the (n_entries, 3) derivative with
    respect to the solution, for the adjoint; direct the derivative with
    respect to every parameter array at fixed u (the material constants,
    and F0 where it is a parameter), keyed like `system.parameters()`.

    In a dynamic step with alpha_f below 1 the stress is that of alpha_f u +
    (1 - alpha_f) u_n, so J reads the State before too: pass it as `before`.
    With `before`, dJ_du is a dict, the seeds of `run_gradient` for a run that
    ends at `state`: {-1: with respect to its u} and, where alpha_f is below
    1, {-2: with respect to that of `before`}.
    At a state at rest their sum is the seed of `equilibrium_gradient`.

    Raises:
        ValueError: With alpha_f below 1, without `before` or with a State
            that is not the one `state` was stepped from.
        NotImplementedError: For a part whose material has history, whose
            stress reads the history the time step started from, and for the
            midpoint rule's stress correction (alpha_f = 1/2).
    """
    domain = _domain(system, part)
    if getattr(domain, "history", False):
        raise NotImplementedError(
            f"stress_measure_gradient: the material of {part!r} has history, and its stress reads the history the time "
            "step started from; that part of the derivative is not built. Difference whole runs"
        )
    check_configuration(system, state)
    between = state.u_alpha is not None
    if between and before is None:
        raise ValueError(
            "stress_measure_gradient: with alpha_f below 1 the stress reads the State before this one too: pass it as "
            "`before`, and give the dJ_du returned to run_gradient with every state of the run (`equilibrate` does not "
            'return it: use method="static")'
        )
    if between and state.alpha_f == 0.5 and getattr(domain, "midpoint_correction", False):
        raise NotImplementedError(
            "stress_measure_gradient: the derivative of FEBio's stress correction at alpha_f = 1/2 (rhoi = 1) is not built"
        )
    params = system.parameters()
    for array in params.values():
        array.grad.zero_()
    A = wp.array(np.asarray(weights, dtype=np.float64), dtype=mat33d, device=system.device)
    total = wp.zeros(1, dtype=wp.float64, device=system.device, requires_grad=True)
    u = wp.clone(state.u, requires_grad=True)
    hold_corrections(system, state)
    trial = state.at(u)
    tape = wp.Tape()
    with step_of(system, state), tape:
        if between:
            start = dataclasses.replace(before, u=wp.clone(before.u, requires_grad=True))
            trial.v = state.v
            interpolate(system, trial, start)
        domain.update(trial)
        wp.launch(
            _projected_stress,
            dim=(domain.count, domain.points),
            inputs=[domain.sigma, A],
            outputs=[total],
            device=system.device,
        )
    if between:
        u_alpha = state.u_alpha.numpy()
        if abs(trial.u_alpha.numpy() - u_alpha).max() > 1e-12 * abs(u_alpha).max():
            raise ValueError("stress_measure_gradient: `before` is not the State that `state` was stepped from")
    tape.backward(total)
    J = float(total.numpy()[0])
    dJ_du = u.grad.numpy().copy()
    if before is not None:
        dJ_du = {-1: dJ_du}
        if between:
            dJ_du[-2] = start.u.grad.numpy().copy()
    direct = {key: array.grad.numpy().copy() for key, array in params.items()}
    tape.zero()
    for array in params.values():
        array.grad.zero_()
    return J, dJ_du, direct


def part_triangles(system: System, part: str) -> np.ndarray:
    """(E, 3) zero-based node numbers of the mesh of a tri3 shell part, in
    the order of its elements, read from the term's connectivity: the front
    face of each wedge (elements/brick_domain.py, BrickDomain)."""
    domain = _domain(system, part)
    if getattr(domain, "element_type", None) != "tri3":
        raise ValueError(f"{part!r}: a template is built for tri3 shell parts")
    entries = system.fields.entries_of("displacement")
    node_of = np.full(int(entries.max()) + 1, -1)
    node_of[entries[entries >= 0]] = np.flatnonzero(entries >= 0)
    front = domain.emap.numpy()[:, 3:6]
    return node_of[front]


def rigid_directions(template) -> np.ndarray:
    """(3, N, 2) the template's two translations and its rotation about
    the origin, in its plane: the free directions of the gradient."""
    T = np.asarray(template, dtype=np.float64)
    return np.stack(
        [
            np.tile([1.0, 0.0], (len(T), 1)),
            np.tile([0.0, 1.0], (len(T), 1)),
            np.column_stack([-T[:, 1], T[:, 0]]),
        ]
    )


class TemplateParameter:
    """The flat template of a tri3 "prestrain elastic" shell part as the
    parameter of its F0. Made by `attach_template`.

    Attributes:
        system: The system it is attached to.
        part: The part's name.
        domain: The part's term, with F0 as its parameter array
            `prestrain`.
        template: (N, 2) template coordinates of the mesh's nodes, a Warp
            array of vec2d with a gradient (nodes outside the part are
            carried and get no gradient).
        surface: (N, 3) the surface F0 is measured on, fixed.
        triangles: (E, 3) the part's tri3, zero-based mesh nodes.
    """

    def __init__(self, system: System, part: str, template, surface, triangles):
        self.system = system
        self.part = part
        self.domain = _domain(system, part)
        device = system.device
        self.template = wp.array(np.asarray(template, dtype=np.float64), dtype=vec2d, requires_grad=True, device=device)
        self.surface = wp.array(np.asarray(surface, dtype=np.float64), dtype=vec3d, device=device)
        self.triangles = wp.array(np.asarray(triangles, dtype=np.int32), dtype=wp.int32, device=device)

    @property
    def key(self) -> str:
        """The name of F0 in `system.parameters()`."""
        return f"{self.part}.prestrain"

    def apply(self) -> None:
        """Write the part's F0 from the template, by the kernel of
        materials/template_prestrain.py. The launch has the template as an
        input and F0 as its output, so it can be recorded on a tape before
        `solve_on_tape` (sensitivity/adjoint.py)."""
        wp.launch(
            template_prestrain_kernel,
            dim=self.triangles.shape[0],
            inputs=[self.surface, self.template, self.triangles],
            outputs=[self.domain.prestrain],
            device=self.system.device,
        )

    def set(self, template) -> None:
        """New template coordinates, (N, 2), and the F0 they give."""
        self.template.assign(np.asarray(template, dtype=np.float64))
        self.apply()

    def gradient(self, dJ_dF0) -> np.ndarray:
        """dJ/dT, (N, 2), from dJ/dF0, (E, 3, 3): the reverse pass of the
        kernel that makes F0. Leaves no gradient behind."""
        g = wp.array(np.asarray(dJ_dF0, dtype=np.float64), dtype=mat33d, device=self.system.device)
        tape = wp.Tape()
        with tape:
            self.apply()
        tape.backward(grads={self.domain.prestrain: g})
        out = self.template.grad.numpy().copy()
        tape.zero()
        self.domain.prestrain.grad.zero_()
        return out


def attach_template(system: System, part: str, template, surface, rtol: float = 1e-10) -> TemplateParameter:
    """Make the template of a tri3 "prestrain elastic" shell part the
    parameter of its F0.

    The part's F0 becomes a parameter array (`prestrain_as_parameter`), and
    the template and the surface are checked against the F0 the input
    holds: the F0 they give must be the input's to `rtol` of its largest
    entry, so that the input, FEBio's with its F0 map, and the template
    describe one model. Then F0 is written from the template.

    The child material must be isotropic (no material axes, refused
    otherwise): the free directions (`rigid_directions`) and the checks
    assume it. An isotropic child sees F0 only through F0 F0^T.

    Args:
        system: A system from `build_system`.
        part: The name of the shell part.
        template: (N, 2) template coordinates of the mesh's nodes.
        surface: (N, 3) the surface F0 is measured on: the mesh's nodes, or
            on the midsurface convention the planned surface (the mesh moved
            by half the director, fixed).
        rtol: The agreement asked of the input's F0.
    """
    domain = _domain(system, part)
    geometry = [f.name for f in domain.material.model.geometry]
    if len(geometry) > 1:
        # The child has fields of its own: material axes. They are read in
        # the frame of F0's domain, the template's, so a rotation of the
        # template in its plane turns the fibers with it and is no longer
        # free; carrying the axes with the template is not built (X5).
        raise NotImplementedError(
            f"{part!r}: a template for a prestrain material whose child has material axes "
            f"({', '.join(geometry[1:])}) is not built: the gradient assumes an isotropic child, for which "
            "the template's rotation in its plane is free"
        )
    triangles = part_triangles(system, part)
    check_triangles(surface, template, triangles)
    held = domain.prestrain_as_parameter().numpy().copy()
    parameter = TemplateParameter(system, part, template, surface, triangles)
    parameter.apply()
    made = domain.prestrain.numpy()
    gap = np.abs(made - held).max()
    if gap > rtol * np.abs(held).max():
        domain.prestrain.assign(held)
        raise ValueError(
            f"{part!r}: the template and the surface give an F0 that differs from the input's by {gap:.3g} "
            "(largest entry); give the surface F0 was measured on (on the midsurface convention, the planned surface)"
        )
    return parameter


def template_gradient(
    system: System,
    template: TemplateParameter,
    state: State,
    dJ_du=None,
    stress_weights=None,
    linear_solver: str = "auto",
) -> np.ndarray:
    """dJ/dT, (N, 2), at a converged static state.

    J is a function of the solution (its derivative `dJ_du`, (n_entries,
    3)), plus `stress_measure(system, state, template.part,
    stress_weights)` where weights are given. One adjoint solve at `state`
    (`parameter_gradient`), the direct part of the stress measure, and the
    reverse pass of the kernel from T to F0.
    """
    n = system.fields.free.shape[0]
    total = np.zeros((n, 3)) if dJ_du is None else np.asarray(dJ_du, dtype=np.float64).copy()
    direct = None
    if stress_weights is not None:
        _, g_u, direct = stress_measure_gradient(system, state, template.part, stress_weights)
        total += g_u
    gradients, _ = parameter_gradient(system, state, total, linear_solver)
    dJ_dF0 = gradients[template.key]
    if direct is not None:
        dJ_dF0 = dJ_dF0 + direct[template.key]
    return template.gradient(dJ_dF0)
