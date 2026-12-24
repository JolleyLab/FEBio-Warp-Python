"""Implicit dynamics: FEBio's time integration, on the device.

Design note: docs/design/dynamics.md.

FEBio counterpart
    FESolidSolver2: Init (the parameter rules), InitAccelerations, PrepStep
    and UpdateKinematics (velocity and acceleration from the displacement),
    ExternalForces (inertial forces) and StiffnessMatrix (the mass matrix
    scaled by alpha_m / (beta dt^2)).
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FESolidSolver2.cpp

Same as FEBio
    The parameters and their rules, the update of velocity and acceleration,
    the consistent mass, the inertial force on alpha_m a + (1 - alpha_m) a_n,
    the scaling of the mass in the stiffness, and the initial accelerations
    from M a = F when a load acts at time zero.

Different, and why
    Velocity and acceleration are arrays of the State, one 3-vector per entry
    of the field table, beside the displacement (decision D2). FEBio keeps
    them on the nodes. A step is then a function from one State to the next,
    which is what an adjoint over steps replays.
    The mass is not assembled as a matrix of its own. A domain's mass couples
    the node pairs its stiffness blocks couple, so the system keeps one
    number per block of its buffer (assembly/system.py) and the mass enters
    the residual and the tangent through the blocks that are already there.

Built for the device
    One kernel over entries updates v and a from u after every increment; no
    host round trip. It reads the previous state and writes each element of
    its outputs once, so a tape can pass through it.

alpha_f below 1 (generalized alpha, and the midpoint rule at 1/2)
    FEBio evaluates its elastic domains and its truss domain at
    alpha_f x + (1 - alpha_f) x_n and a body force at the velocity
    alpha_f v + (1 - alpha_f) v_n, and scales their stiffness with alpha_f;
    everything else (surface loads, contact, springs, beams, constraints)
    stays at the end of the time step. `interpolate` forms the two arrays
    once per iterate, in one kernel, and the State carries them
    (State.u_alpha, State.v_alpha, State.domain_u). At alpha_f = 1 nothing
    is formed and every term reads what it read before.

Elsewhere
    Rigid body inertia (constraints/rigid_system.py); initial velocities
    (analysis/initial.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from ..assembly.system import State, System
from ..elements.beam_domain import rotation_from_vector
from ..solvers.linear.warp_linear import solve

vec3d = wp.vec3d


@dataclass(frozen=True)
class TimeIntegration:
    """alpha_f, alpha_m, beta, gamma by FEBio's rules (FESolidSolver2::Init).

    rhoi = -1          alpha_f = alpha_m = 1, beta = 1/4, gamma = 1/2
    rhoi in [0, 1]     alpha_f = 1/(1 + rhoi), alpha_m = (2 - rhoi)/(1 + rhoi),
                       beta = (1 + alpha_m - alpha_f)^2 / 4,
                       gamma = 1/2 + alpha_m - alpha_f
    any other value    alpha_f = alpha_m = alpha, with beta and gamma as given
                       (the default: rhoi = -2, alpha = 1, beta = 1/4, gamma = 1/2)
    """

    alpha_f: float = 1.0
    alpha_m: float = 1.0
    beta: float = 0.25
    gamma: float = 0.5

    @classmethod
    def from_solver(cls, solver) -> TimeIntegration:
        get = (lambda tag, default: float(solver.get(tag, default))) if solver is not None else (lambda _, d: d)
        rhoi, alpha, beta, gamma = get("rhoi", -2.0), get("alpha", 1.0), get("beta", 0.25), get("gamma", 0.5)
        if rhoi == -1.0:
            return cls(1.0, 1.0, 0.25, 0.5)
        if 0.0 <= rhoi <= 1.0:
            alpha_f = 1.0 / (1.0 + rhoi)
            alpha_m = (2.0 - rhoi) / (1.0 + rhoi)
            return cls(alpha_f, alpha_m, (1.0 + alpha_m - alpha_f) ** 2 / 4.0, 0.5 + alpha_m - alpha_f)
        return cls(alpha, alpha, beta, gamma)

    @classmethod
    def from_control(cls, control) -> TimeIntegration | None:
        """The settings of a step, or None for a static step."""
        if str(control.get("analysis", "STATIC")).upper() != "DYNAMIC":
            return None
        return cls.from_solver(control.child("solver"))


def is_dynamic(model) -> bool:
    return any(str(s.control.get("analysis", "STATIC")).upper() == "DYNAMIC" for s in model.steps)


@wp.kernel
def _kinematics(
    u: wp.array(dtype=vec3d),
    u_n: wp.array(dtype=vec3d),
    v_n: wp.array(dtype=vec3d),
    a_n: wp.array(dtype=vec3d),
    dt: wp.float64,
    beta: wp.float64,
    gamma: wp.float64,
    alpha_m: wp.float64,
    v: wp.array(dtype=vec3d),
    a: wp.array(dtype=vec3d),
    a_mass: wp.array(dtype=vec3d),
):
    """FESolidSolver2::UpdateKinematics for every entry (displacement and
    shell displacement alike):

        a = (u - u_n) / (beta dt^2) - v_n / (beta dt) + (1 - 1/(2 beta)) a_n
        v = v_n + ((1 - gamma) a_n + gamma a) dt

    and the acceleration the inertial force acts on,
    alpha_m a + (1 - alpha_m) a_n (FEElasticSolidDomain::UpdateElementStress).
    With u = u_n it is the start of a step (PrepStep).
    """
    i = wp.tid()
    one = wp.float64(1.0)
    at = (u[i] - u_n[i]) / (beta * dt * dt) - v_n[i] / (beta * dt) + (one - wp.float64(0.5) / beta) * a_n[i]
    a[i] = at
    v[i] = v_n[i] + ((one - gamma) * a_n[i] + gamma * at) * dt
    a_mass[i] = alpha_m * at + (one - alpha_m) * a_n[i]


@wp.kernel
def _rotation_kinematics(
    is_rotation: wp.array(dtype=wp.int32),
    increment: wp.array(dtype=vec3d),
    u_n: wp.array(dtype=vec3d),
    v_n: wp.array(dtype=vec3d),
    a_n: wp.array(dtype=vec3d),
    dt: wp.float64,
    beta: wp.float64,
    gamma: wp.float64,
    v: wp.array(dtype=vec3d),
    a: wp.array(dtype=vec3d),
    a_mass: wp.array(dtype=vec3d),
):
    """FESolidSolver2::UpdateKinematics, "beam kinematics": the angular
    velocity and acceleration of a beam node, which the entries of the
    variable `rotation` hold in `v` and `a`, in spatial form.

    With Q_n the rotation of the node at the start of the time step (from
    its rotation vector u_n), r the rotation it has turned by since
    (`increment`), and W_n, A_n the old angular velocity and acceleration in
    material form (Q_n^T w_n, Q_n^T a_n):

        R   = Q_n^T r                                 the increment, material
        A   = (R - W_n dt) / (beta dt^2) + (1 - 1/(2 beta)) A_n
        W   = R gamma / (beta dt) + (1 - gamma/beta) W_n
              + dt (1 - gamma/(2 beta)) A_n
        w = Q W,  a = Q A,   Q = exp(r) Q_n

    Newmark's update on the rotation increment, in the material frame. The
    inertial force of the beam reads these (elements/beam_domain.py); the
    mass blocks do not act on rotation entries, so `a_mass` there is only
    kept equal to `a`."""
    i = wp.tid()
    if is_rotation[i] == 0:
        return
    one = wp.float64(1.0)
    half = wp.float64(0.5)
    Qn = rotation_from_vector(u_n[i])
    QnT = wp.transpose(Qn)
    Wn = QnT * v_n[i]
    An = QnT * a_n[i]
    R = QnT * increment[i]
    A = (R - Wn * dt) / (beta * dt * dt) + (one - half / beta) * An
    W = R * (gamma / (beta * dt)) + (one - gamma / beta) * Wn + (dt * (one - half * gamma / beta)) * An
    Q = rotation_from_vector(increment[i]) * Qn
    v[i] = Q * W
    a[i] = Q * A
    a_mass[i] = a[i]


@wp.kernel
def _interpolate(
    u: wp.array(dtype=vec3d),
    u_n: wp.array(dtype=vec3d),
    v: wp.array(dtype=vec3d),
    v_n: wp.array(dtype=vec3d),
    alpha_f: wp.float64,
    u_alpha: wp.array(dtype=vec3d),
    v_alpha: wp.array(dtype=vec3d),
):
    """The configuration and the velocity FEBio's domains are evaluated at
    when alpha_f is below 1:

        x_alpha = alpha_f x + (1 - alpha_f) x_n
            FESolidDomain::GetCurrentNodalCoordinates(el, r, alpha), and the
            same lines of FEElasticShellDomain, FE3FieldElasticSolidDomain
            and FELinearTrussDomain
        v_alpha = alpha_f v + (1 - alpha_f) v_n
            UpdateElementStress of the same domains, into
            FEElasticMaterialPoint::m_v, which FEMassDamping::force reads

    The reference positions are the same in both, so the displacement is
    interpolated. Every element is written once: a tape passes through."""
    i = wp.tid()
    rest = wp.float64(1.0) - alpha_f
    u_alpha[i] = alpha_f * u[i] + rest * u_n[i]
    v_alpha[i] = alpha_f * v[i] + rest * v_n[i]


def interpolate(system: System, state: State, before: State) -> None:
    """Give `state` what a time step with alpha_f below 1 needs, from its
    own u and v and the State `before` it was stepped from: `u_alpha`,
    `v_alpha`, `alpha_f`, and for the midpoint rule `u_previous` and
    `energy_reference`. Nothing is done when alpha_f = 1.

    Called after every update of v and a (`update_kinematics`), and by
    whatever replays a step outside the Newton loop (the reverse sweep, the
    forward sensitivities, the tangent check), after its own launch of
    `_kinematics` and inside its tape if it has one.
    """
    ti = system.time_integration
    if ti is None or ti.alpha_f == 1.0 or state.v is None:
        return
    n, device = system.n, system.device
    if state.u_alpha is None:
        state.u_alpha = wp.zeros(n, dtype=vec3d, device=device, requires_grad=True)
        state.v_alpha = wp.zeros(n, dtype=vec3d, device=device, requires_grad=True)
    v_before = before.v if before.v is not None else wp.zeros(n, dtype=vec3d, device=device)
    wp.launch(
        _interpolate,
        dim=n,
        inputs=[state.u, before.u, state.v, v_before, ti.alpha_f],
        outputs=[state.u_alpha, state.v_alpha],
        device=device,
    )
    state.alpha_f = ti.alpha_f
    state.u_previous = before.u
    # FEBio's strain energy of the state before (FEElasticMaterialPoint::m_Wp,
    # set from m_Wt in PreSolveUpdate) is that of its deformation only if
    # the time step that reached it was itself at alpha_f = 1/2, the one
    # case in which UpdateElementStress evaluates m_Wt. Otherwise it is the
    # value the material point was made with, zero.
    per_step = system.step_time_integration
    ti_before = per_step[before.step] if per_step is not None else ti
    state.energy_reference = bool(
        before.v is not None and before.dt > 0.0 and ti_before is not None and ti_before.alpha_f == 0.5
    )


def new_dynamic_state(system: System, state0: State, time: float) -> State:
    """The trial State of a step from `state0` to `time`: u copied, v and a
    to be filled by `update_kinematics`."""
    zeros = lambda: wp.zeros(system.n, dtype=vec3d, device=system.device)
    state = State(time, wp.clone(state0.u), v=zeros(), a=zeros(), a_mass=zeros(), dt=time - state0.time)
    if system.is_rotation is not None:
        state.rotation_increment = zeros()
    return state


def update_kinematics(system: System, state: State, state0: State) -> None:
    """v and a of `state` from its u and the previous state. One launch."""
    ti = system.time_integration
    wp.launch(
        _kinematics,
        dim=system.n,
        inputs=[state.u, state0.u, state0.v, state0.a, state.dt, ti.beta, ti.gamma, ti.alpha_m],
        outputs=[state.v, state.a, state.a_mass],
        device=system.device,
    )
    if system.is_rotation is not None and state.rotation_increment is not None:
        # The entries of beam rotations hold angular quantities, with a rule
        # of their own.
        wp.launch(
            _rotation_kinematics,
            dim=system.n,
            inputs=[
                system.is_rotation,
                state.rotation_increment,
                state0.u,
                state0.v,
                state0.a,
                state.dt,
                ti.beta,
                ti.gamma,
            ],
            outputs=[state.v, state.a, state.a_mass],
            device=system.device,
        )
    interpolate(system, state, state0)


def static_predictor(system: System, state: State, state0: State) -> None:
    """Velocity and acceleration of a static time step that follows a
    dynamic step: what FEBio's nodes hold after it.

    FESolidSolver2::PrepStep applies the predictor of the time integration
    in every analysis type,

        a = (1 - 1/(2 beta)) a_n - v_n / (beta dt)
        v = v_n + ((1 - gamma) a_n + gamma a) dt

    and UpdateKinematics, which would correct both for the displacement of
    the time step, is inside `if DYNAMIC`. So in a static step the nodal
    velocity and acceleration are these values, from one time step to the
    next: with the defaults (beta 1/4, gamma 1/2) the velocity changes sign
    in every time step, v = -v_n, and a = -a_n - 4 v_n / dt. They enter no
    force of a static step but that of `mass damping` on a three-field
    solid or a truss (System._static_damping_residual), and a dynamic step
    that follows starts from them. beta and gamma are the solver's own
    parameters of the static step (FESolidSolver2::Init applies the rules
    of `rhoi` only to a dynamic step): the input's `beta` and `gamma`, or
    1/4 and 1/2.

    The formulas are those of `_kinematics` with the displacement of the
    start of the time step, which is how they are evaluated.

    A solve at the time of `state0` (`equilibrate`) is no time step: the
    nodes keep what they hold.
    """
    n, device = system.n, system.device
    solver = system.model.steps[system.step].control.child("solver")
    beta = float(solver.get("beta", 0.25)) if solver is not None else 0.25
    gamma = float(solver.get("gamma", 0.5)) if solver is not None else 0.5
    zeros = lambda: wp.zeros(n, dtype=vec3d, device=device)
    if state.dt == 0.0:
        state.v, state.a = wp.clone(state0.v), wp.clone(state0.a)
    else:
        state.v, state.a = zeros(), zeros()
        wp.launch(
            _kinematics,
            dim=n,
            inputs=[state0.u, state0.u, state0.v, state0.a, state.dt, beta, gamma, 1.0],
            outputs=[state.v, state.a, zeros()],
            device=device,
        )
    # The velocity FEBio's solid and shell material points keep: that of
    # the last dynamic update, carried through the static step. With alpha_f
    # below 1 it is the interpolated one (State.domain_v), which is what
    # UpdateElementStress last wrote to m_v: on the shell patch with rhoi
    # 0.5 in its dynamic step the static states are FEBio's to 1e-12 with
    # it, and 3e-3 off with the velocity of the end of the step.
    state.v_material = state0.v_material if state0.v_material is not None else state0.domain_v
    # And its acceleration, alpha_m a + (1 - alpha_m) a_n (State.a_mass),
    # which only the plot variable "acceleration" reads.
    state.a_material = state0.a_material if state0.v_material is not None else state0.a_mass


def initial_state(system: System, linear_solver: str = "auto") -> State:
    """The State at time zero of a dynamic step: at rest, with FEBio's
    initial accelerations.

    FESolidSolver2::InitAccelerations: the applied loads at time zero (no
    internal force) are balanced by the mass alone, M a = F on the free
    components, and only if F is not zero. A load that is stepped on at time
    zero therefore starts the motion with the right acceleration.
    """
    n, device = system.n, system.device
    zeros = lambda: wp.zeros(n, dtype=vec3d, device=device)
    state = State(0.0, zeros(), v=zeros(), a=zeros(), a_mass=zeros(), dt=0.0)
    system.update(state)
    # The terms write the (row, column) of their blocks when they linearize.
    # The mass uses those positions, so one tangent comes first.
    system.tangent(state)
    F = zeros()
    for term in system.terms:
        if not term.internal:
            term.residual(state, None, F)
    if system.reduction is not None:
        # A load on a node of a rigid body acts on the body.
        system.reduction.carry_residual(F)
    system.mask(F)
    if float(wp.utils.array_inner(F, F)) > 0.0:
        A = system.mass_matrix()
        a0, _ = solve(A, F, linear_solver)
        system.mask(a0)
        if system.is_rotation is not None:
            # FEBio solves for the rotation components too and keeps only
            # the accelerations of the displacement (and of the shell
            # displacement): a beam node starts with no angular acceleration.
            host = a0.numpy()
            host[system.is_rotation.numpy() == 1] = 0.0
            a0 = wp.array(host, dtype=vec3d, device=device)
        state.a = a0
        state.a_mass = wp.clone(a0)
        for term in system.terms:
            # A term with accelerations of its own takes them (the rigid
            # system: the angular acceleration of a body, and the
            # acceleration of the nodes that follow one).
            if hasattr(term, "take_initial_accelerations"):
                term.take_initial_accelerations(state)
    return state


def lumped_mass(system: System) -> np.ndarray:
    """Row sums of the mass blocks per entry, on the host. For checks: the
    total is the mass of the model (once per face for a shell)."""
    out = np.zeros(system.n)
    np.add.at(out, system.rows.numpy()[: system.block_count], system.mass.numpy())
    return out
