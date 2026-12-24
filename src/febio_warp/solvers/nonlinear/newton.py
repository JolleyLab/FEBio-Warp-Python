"""Newton and quasi-Newton iteration for one time step.

docs/design/run_path.md, section 3; the strategies: docs/design/linear_solve.md.

FEBio counterpart
    FENewtonSolver::SolveStep and FESolidSolver2::Quasin: the iteration, the
    handling of prescribed degrees of freedom, and the convergence tests.
    FENewtonStrategy and its classes (BFGSSolver, FEBroydenStrategy,
    FEFullNewtonStrategy, FEModifiedNewtonStrategy): what is solved with
    between reformations of the stiffness, and when it is reformed.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FENewtonSolver.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESolidSolver2.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/BFGSSolver.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEBroydenStrategy.cpp

Same as FEBio
    R = F_external - F_internal. In the first iteration the increment of the
    prescribed components enters the right-hand side through the stiffness
    and is then applied. Convergence on dtol, etol, rtol with min_residual,
    within max_refs reformations. FEBio's line search (line_search below).
    With a strategy made by `strategy_from_settings` (the run's choice
    nonlinear="input"): the strategy the input asks for in `qn_method`, as
    FEBio runs it. The stiffness is reformed at the start of a step and then
    only when FEBio would (the update count reaches max_ups, an update is
    refused on cmax, the line search step falls below lsmin, the energy norm
    grows); between reformations the factors at hand are used, with BFGS
    or Broyden update vectors around them. Iteration and reformation counts are then
    FEBio's, and so are the step sizes of the automatic time stepper, which
    follow the iteration count.

Different, and why
    A run follows the input's strategy by default (the choice
    nonlinear="input" of analysis/choices.py). Full Newton whatever the
    input asks (`FullNewton`, the tangent reformed every iteration) is the
    choice nonlinear="newton". The converged solution of a step agrees
    within the tolerances; iteration counts differ where FEBio used BFGS.
    The loop holds the solution, the residual, the matrix and the update
    pairs on the device. What crosses to the host each iteration is a few
    scalars: the worst status code, the norms for the convergence tests and
    the two inner products that decide whether an update is taken. The
    inner products of a quasi-Newton solve stay on the device.
    Each iterate is evaluated once: `update` and `residual` after the
    increment give the convergence norms, and a reformation takes its
    tangent from the same point data.

Differentiation
    Nothing of the strategy enters a gradient. The adjoint is solved with
    the transpose of the exact tangent of each converged state, whatever
    path the forward solve took (sensitivity/). With a quasi-Newton strategy
    the factors at convergence are not those of that tangent, so the reverse
    sweep keeps its own factorization.
"""

from __future__ import annotations

import time as clock
from dataclasses import dataclass

import numpy as np
import warp as wp

from ...assembly.system import SolveError, State, System, Term
from ...coverage import QN_METHODS
from ...discretization.fields import PRESCRIBED, UPDATE_RULE
from ...elements.beam_domain import compose_rotation_vectors
from ..linear.warp_linear import factor, is_registered, resolve, solve

vec3d = wp.vec3d


#: The kinds of failure a `Fault` makes, each raised where Newton raises it.
FAULT_KINDS = ("max_refs", "R_out", "non-finite", "max_residual")


@dataclass
class Fault:
    """A time step attempt made to fail on request, for the tests of the
    retry path (docs/design/restart.md, section 10). Not an input setting
    and not FEBio's; nothing of the mechanics reads it.

    Set as `system.fault` before `run`, which hands it to Newton with the
    settings of each step (`NewtonSettings.fault`).

    Args:
        attempt: Which call of `solve_step` fails, counted from 1 over the
            run: every attempt counts, a retried one too.
        iteration: The Newton iterations made in that attempt when it fails
            (an augmentation that does not converge counts as one, as the
            loop counts it); None to fail before the attempt touches
            anything: no term has begun the time step or been updated.
        kind: One of FAULT_KINDS: the error is raised at the place, and
            with the message, of that rule: the reformation limit
            (`max_refs`), the step limit of a contact potential (`R_out`),
            a residual or solution that is not finite (`non-finite`), the
            residual limit (`max_residual`). A fault at an iteration where
            the attempt has converged, or where the place is not reached
            (`max_residual` is tested only when the iterate has not
            converged), does not fire: `fired` says whether it did.
    """

    attempt: int
    iteration: int | None = None
    kind: str = "max_refs"
    #: Attempts seen so far, and whether the fault has fired.
    attempts: int = 0
    fired: bool = False

    def __post_init__(self):
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"Fault: kind {self.kind!r} is not one of {FAULT_KINDS}")

    def arm(self) -> bool:
        """Count an attempt; True when it is the one that fails."""
        self.attempts += 1
        return not self.fired and self.attempts == self.attempt

    def fires(self, kind: str, iteration: int) -> bool:
        """At the place of `kind` in iteration `iteration` of the armed attempt."""
        if self.fired or kind != self.kind or iteration != self.iteration:
            return False
        self.fired = True
        return True


@dataclass
class NewtonSettings:
    """Defaults from the FENewtonSolver and FESolidSolver2 constructors."""

    dtol: float = 0.001
    etol: float = 0.01
    rtol: float = 0.0
    min_residual: float = 1e-20
    max_refs: int = 15
    # Line search (FELineSearch). FEBio's defaults; lstol = 0 switches it off.
    lstol: float = 0.9
    lsmin: float = 0.01
    lsiter: int = 5
    ls_check_jacobians: bool = False
    # The run choice line_search (analysis/choices.py): "febio" (FELineSearch)
    # or "bracket" (`bracket_line_search`). Not an input setting.
    line_search: str = "febio"
    # The strategy between reformations (FENewtonSolver, FENewtonStrategy).
    # Read from the input always; followed only by a strategy made with
    # `strategy_from_settings` (nonlinear="input").
    qn_method: str = "BFGS"
    max_ups: int = 10
    max_buffer_size: int = 0  # 0: max_ups
    cycle_buffer: bool = True
    cmax: float = 1e5
    reform_each_time_step: bool = True
    reform_augment: bool = False  # a reformation after every augmentation
    diverge_reform: bool = True
    max_residual: float = 0.0  # 0: not checked
    # A failure made on request (`Fault`, tests of the retry path); None in a run.
    fault: Fault | None = None

    @classmethod
    def from_record(cls, solver):
        s = cls()
        if solver is not None:
            s.dtol = float(solver.get("dtol", s.dtol))
            s.etol = float(solver.get("etol", s.etol))
            s.rtol = float(solver.get("rtol", s.rtol))
            s.min_residual = float(solver.get("min_residual", s.min_residual))
            s.max_refs = int(solver.get("max_refs", s.max_refs))
            s.lstol = float(solver.get("lstol", s.lstol))
            s.lsmin = float(solver.get("lsmin", s.lsmin))
            s.lsiter = int(solver.get("lsiter", s.lsiter))
            s.ls_check_jacobians = bool(int(solver.get("ls_check_jacobians", s.ls_check_jacobians)))
            s.reform_each_time_step = bool(int(solver.get("reform_each_time_step", s.reform_each_time_step)))
            s.reform_augment = bool(int(solver.get("reform_augment", s.reform_augment)))
            s.diverge_reform = bool(int(solver.get("diverge_reform", s.diverge_reform)))
            s.max_residual = float(solver.get("max_residual", s.max_residual))
            qn = solver.child("qn_method")
            if qn is not None:
                # <qn_method type="BFGS"> with its settings as children.
                s.qn_method = str(qn.type or qn.value or s.qn_method)
                if s.qn_method in ("full Newton", "modified Newton"):
                    s.max_ups = 0  # the constructors of FEBio's two classes
                s.max_ups = int(qn.get("max_ups", s.max_ups))
                s.max_buffer_size = int(qn.get("max_buffer_size", s.max_buffer_size))
                s.cycle_buffer = bool(int(qn.get("cycle_buffer", s.cycle_buffer)))
                s.cmax = float(qn.get("cmax", s.cmax))
        return s


@wp.kernel
def _prescribed_increment(
    u: wp.array(dtype=vec3d),
    target: wp.array(dtype=vec3d),
    prescribed: wp.array(dtype=vec3d),
    du: wp.array(dtype=vec3d),
):
    """du = target - u on prescribed components, zero elsewhere."""
    i = wp.tid()
    du[i] = wp.cw_mul(prescribed[i], target[i] - u[i])


@wp.kernel
def _largest_move(du: wp.array(dtype=vec3d), largest: wp.array(dtype=wp.float64)):
    """largest[0] = max over entries of |du|^2, on the device."""
    i = wp.tid()
    wp.atomic_max(largest, 0, wp.length_sq(du[i]))


@wp.kernel
def _largest_on_rows(du: wp.array(dtype=vec3d), rows: wp.array(dtype=wp.int32), largest: wp.array(dtype=wp.float64)):
    """largest[0] = max over the given entries of |du|^2, on the device."""
    i = wp.tid()
    wp.atomic_max(largest, 0, wp.length_sq(du[rows[i]]))


@wp.kernel
def _set_scaled_sum(base: wp.array(dtype=vec3d), du: wp.array(dtype=vec3d), s: wp.float64, u: wp.array(dtype=vec3d)):
    """u = base + s du: the trial displacement of a line search."""
    i = wp.tid()
    u[i] = base[i] + s * du[i]


@wp.kernel
def _scale(x: wp.array(dtype=vec3d), s: wp.float64):
    i = wp.tid()
    x[i] = s * x[i]


def line_search(settings: NewtonSettings, r0: float, evaluate):
    """FEBio's line search (FELineSearch::DoLineSearch, after Bonet and Wood,
    "Nonlinear Continuum Mechanics for Finite Element Analysis").

    evaluate(s) moves the model to u + s du, updates it and returns
    r(s) = du . R(u + s du); it may raise SolveError where FEBio would throw
    (a negative Jacobian). r0 = du . R(u). A step is accepted when
    |r(s) / r0| <= lstol. Otherwise s is updated from a quadratic through
    r0 and r(s), at most lsiter times; after that the step with the smallest
    |r| seen is taken. A step that falls below lsmin is replaced by 0.5, as
    FEBio does (and NIKE3D before it). With ls_check_jacobians, a step whose
    update fails is halved, at most lsiter times, and lsmin is not applied.

    Returns the step taken; the model is left at it.
    """

    def update(s):
        if not settings.ls_check_jacobians:
            return s, evaluate(s)
        for attempt in range(settings.lsiter + 1):
            try:
                return s, evaluate(s)
            except SolveError:
                if attempt == settings.lsiter:
                    raise
                s *= 0.5

    s, smin, rmin, n = 1.0, 1.0, abs(r0), 0
    while True:
        s, r1 = update(s)
        if s < settings.lsmin and not settings.ls_check_jacobians:
            s = 0.5
            evaluate(s)
            return s
        if n == 0 or abs(r1) < rmin:
            smin, rmin = s, abs(r1)
        r = 0.0 if abs(r1) < 1e-17 else abs(r1 / r0)
        if r <= settings.lstol:
            return s
        a = r0 / r1
        A = 1.0 + a * (s - 1.0)
        B = a * s * s
        D = B * B - 4.0 * A * B
        if D >= 0.0:
            s = (B + np.sqrt(D)) / (2.0 * A)
            if s < 0.0:
                s = (B - np.sqrt(D)) / (2.0 * A)
            s = max(float(s), 0.0)
        else:
            s = 0.5 * B / A
        n += 1
        if n >= settings.lsiter:
            evaluate(smin)
            return smin


#: The bracketing search: accept where |r(s) / r0| is below this, after at
#: most BRACKET_STEPS evaluations between the two signs.
BRACKET_TOLERANCE = 0.5
BRACKET_STEPS = 10


def bracket_line_search(settings: NewtonSettings, r0: float, evaluate):
    """A line search that brackets the root of the work along the step, the
    run choice line_search="bracket" (not FEBio's).

    FEBio's search accepts the first step with |r(s) / r0| <= lstol (0.9 by
    default), interpolating down from s = 1. Where the full step overshoots
    a wall the tangent does not see yet (a wire that slides down a slope and
    across the valley at its foot into the far side), r(1) has the sign
    opposite to r0 and is large, and FEBio's rule takes s near 0.1 at every
    iteration, so the residual falls by a tenth an iteration and the time
    step runs out of reformations on a correct tangent
    (docs/design/beams.md, 'Robustness').

    Here s = 1 is accepted on FEBio's rule (|r(1) / r0| <= lstol). Otherwise,
    when r(1) and r0 differ in sign, the root of r between 0 and 1 is
    bracketed (regula falsi, the trial kept 5 % inside the bracket, with a
    bisection every third step) until |r(s) / r0| <= min(lstol,
    BRACKET_TOLERANCE), at most BRACKET_STEPS evaluations; if none is
    reached, the end of the bracket on the side of r0 (the step that still
    does work) is taken, or, where no trial had the sign of r0, the trial
    with the smallest |r| (which may be past the root). When r(1) has the sign of r0 FEBio's rule is
    followed. With ls_check_jacobians a trial whose update fails (SolveError)
    becomes the far end of the bracket, and a failure at s = 1 hands over to
    FEBio's search, which halves the step. As with FEBio's search, lstol = 0
    switches it off (the caller does not call it).

    The step length only: the residual, the tangent and the converged state
    are those of the model, and the adjoint is unchanged. The caller does
    not count a step below lsmin as converged (`_solve_step`).
    """
    try:
        r1 = evaluate(1.0)
    except SolveError:
        if not settings.ls_check_jacobians:
            raise
        return line_search(settings, r0, evaluate)
    if abs(r1) < 1e-17 or abs(r1) <= settings.lstol * abs(r0):
        return 1.0
    if r1 * r0 > 0.0:
        return line_search(settings, r0, evaluate)
    tolerance = min(settings.lstol, BRACKET_TOLERANCE)
    a, ra, b, rb = 0.0, r0, 1.0, r1
    smin, rmin = 1.0, abs(r1)
    last = 1.0
    for k in range(BRACKET_STEPS):
        if k % 3 == 2 or rb is None:
            s = 0.5 * (a + b)
        else:
            s = a - ra * (b - a) / (rb - ra)
            s = min(max(s, a + 0.05 * (b - a)), b - 0.05 * (b - a))
        try:
            r = evaluate(s)
        except SolveError:
            if not settings.ls_check_jacobians:
                raise
            b, rb, last = s, None, None  # the far end, where the update fails
            continue
        last = s
        if abs(r) < rmin:
            smin, rmin = s, abs(r)
        if abs(r) <= tolerance * abs(r0):
            return s
        if r * ra > 0.0:
            a, ra = s, r
        else:
            b, rb = s, r
    s = a if a > 0.0 else smin
    if s != last:
        evaluate(s)
    return s


@wp.kernel
def _add(u: wp.array(dtype=vec3d), du: wp.array(dtype=vec3d)):
    """The "add" update rule of the field table (displacements)."""
    i = wp.tid()
    u[i] = u[i] + du[i]


def _apply_increment(system: System, u: wp.array, du: wp.array) -> None:
    # Addition, for every variable. The variable "rotation" has another rule
    # for the increments of one time step, applied after this where an
    # iterate is accepted (`_compose_rotations`).
    assert all(UPDATE_RULE[v] in ("add", "compose") for v in system.fields.variables)
    wp.launch(_add, dim=system.n, inputs=[u, du], device=system.device)


@wp.kernel
def _compose_rotations(
    is_rotation: wp.array(dtype=wp.int32),
    free: wp.array(dtype=vec3d),
    du: wp.array(dtype=vec3d),
    Ui_before: wp.array(dtype=vec3d),
    u_start: wp.array(dtype=vec3d),
    dynamic: int,
    Ui: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
):
    """FESolidSolver2::UpdateIncrements for the rotation of a beam node: the
    total increment of the time step is the rotation vector of
    exp(du) exp(Ui), not du + Ui, at the free components; in a static step
    the nodal value is the value at the start of the time step plus that
    total (the scatter of Ut + Ui in UpdateKinematics). `Ui` and `u` come in
    with du added. In a dynamic step the nodal value is already that of the
    step taken (`_dynamic_rotations`) and is left as it is."""
    i = wp.tid()
    if is_rotation[i] == 0:
        return
    f = free[i]
    if f[0] == wp.float64(0.0) and f[1] == wp.float64(0.0) and f[2] == wp.float64(0.0):
        return
    total = compose_rotation_vectors(du[i], Ui_before[i])
    # Only the free components are written, as FEBio writes those with an
    # equation number.
    total = wp.cw_mul(total, f) + wp.cw_mul(Ui[i], vec3d(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0)) - f)
    if dynamic == 0:
        u[i] = u[i] + (total - Ui[i])
    Ui[i] = total


@wp.kernel
def _dynamic_rotations(
    is_rotation: wp.array(dtype=wp.int32),
    free: wp.array(dtype=vec3d),
    du: wp.array(dtype=vec3d),
    scale: wp.float64,
    Ui: wp.array(dtype=vec3d),
    u_start: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    increment: wp.array(dtype=vec3d),
):
    """FESolidSolver2::UpdateKinematics in a dynamic step, for the rotation
    of a beam node, at a trial increment `scale * du` on top of the
    increments `Ui` accepted in this time step.

    A free node has turned by r = exp(scale du) exp(Ui) since the start of
    the time step, and its rotation vector is that of r Q_n, with Q_n the
    rotation at the start: in a dynamic step FEBio sets the nodal value so,
    where a static step adds. A node whose rotation is prescribed or fixed
    has turned by Q_n^T Q_t, from its old vector to its new one. `increment`
    takes r, which the angular velocity and acceleration are updated from
    (analysis/dynamics.py). `u` comes in as u_base + scale du."""
    i = wp.tid()
    if is_rotation[i] == 0:
        return
    f = free[i]
    if f[0] == wp.float64(0.0) and f[1] == wp.float64(0.0) and f[2] == wp.float64(0.0):
        increment[i] = compose_rotation_vectors(-u_start[i], u[i])
        return
    r = compose_rotation_vectors(scale * du[i], Ui[i])
    increment[i] = r
    u[i] = compose_rotation_vectors(r, u_start[i])


@wp.kernel
def _rotation_totals(
    is_rotation: wp.array(dtype=wp.int32),
    free: wp.array(dtype=vec3d),
    Ui: wp.array(dtype=vec3d),
    u_start: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    total: wp.array(dtype=vec3d),
):
    """What the next time step starts from: the entries as they are, but for
    the rotation of a beam node, where FEBio composes the increment of the
    time step with the total before it, as rotations, when the time step
    has converged (FESolidSolver2::Quasin, UpdateIncrements(m_Ut, m_Ui)).
    The value of the converged state itself, which FEBio plots, is the sum
    of the two; the two differ after a time step that turns the node about
    another axis than the total before it, or past 2 pi
    (`compose_rotation_vectors`)."""
    i = wp.tid()
    total[i] = u[i]
    if is_rotation[i] == 0:
        return
    f = free[i]
    if f[0] == wp.float64(0.0) and f[1] == wp.float64(0.0) and f[2] == wp.float64(0.0):
        return
    one = vec3d(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0))
    composed = compose_rotation_vectors(wp.cw_mul(Ui[i], f), wp.cw_mul(u_start[i], f))
    total[i] = wp.cw_mul(composed, f) + wp.cw_mul(u[i], one - f)


#: Counters of the Newton loop, for measurements. The seconds are measured
#: only with TIMING set, since on a CUDA device each reading waits for the
#: device, which a run otherwise does not.
STATS = {
    "iterations": 0,
    # Of the last attempt at a time step: the iterations it completed. For one
    # that failed, FEBio's m_niter, which leaves out the iteration it failed in.
    "attempt_iterations": 0,
    "residual_evaluations": 0,
    "reformations": 0,
    "updates": 0,
    "seconds_assembly": 0.0,  # tangent and matrix, without the factorization
    "seconds_residual": 0.0,  # update of the terms and residual
    "seconds_update": 0.0,  # the quasi-Newton update and its pair loops
    "seconds_linear": 0.0,  # the linear solve of a strategy that does not factor apart (solve())
}
TIMING = False


def reset_stats() -> None:
    for k, value in STATS.items():
        STATS[k] = 0 if isinstance(value, int) else 0.0


class _Timer:
    """Adds the seconds of a block to STATS[key], if TIMING is set."""

    def __init__(self, key: str, device):
        self.key, self.device = key, device

    def __enter__(self):
        if TIMING:
            if self.device.is_cuda:
                wp.synchronize_device(self.device)
            self.t = clock.perf_counter()

    def __exit__(self, *_):
        if TIMING:
            if self.device.is_cuda:
                wp.synchronize_device(self.device)
            STATS[self.key] += clock.perf_counter() - self.t


@wp.kernel
def _axpy_by(x: wp.array(dtype=vec3d), a: wp.array(dtype=wp.float64), k: int, y: wp.array(dtype=vec3d)):
    """y += a[k] x, with the coefficient read on the device."""
    i = wp.tid()
    y[i] = y[i] + a[k] * x[i]


@wp.kernel
def _bfgs_g_and_h(
    R0: wp.array(dtype=vec3d),
    R1: wp.array(dtype=vec3d),
    s: wp.float64,
    G: wp.array(dtype=vec3d),
    H: wp.array(dtype=vec3d),
):
    """G = R0 - R1 and H = s R0 (BFGSSolver::Update)."""
    i = wp.tid()
    G[i] = R0[i] - R1[i]
    H[i] = s * R0[i]


@wp.kernel
def _bfgs_pair(
    D: wp.array(dtype=vec3d),
    G: wp.array(dtype=vec3d),
    H: wp.array(dtype=vec3d),
    c: wp.float64,
    dgi: wp.float64,
    v: wp.array(dtype=vec3d),
    w: wp.array(dtype=vec3d),
):
    """v = -c H - G and w = D / (D . G) (BFGSSolver::Update)."""
    i = wp.tid()
    v[i] = -c * H[i] - G[i]
    w[i] = dgi * D[i]


class Strategy:
    """What a step solves with between reformations of the stiffness, and
    when it reforms. One object serves the time steps of one analysis step:
    the factors, and the request for a reformation after a failed time step,
    outlive a time step. `run` makes a new object for each analysis step, as
    FEBio has one solver per step (analysis/steps.py).

    FEBio counterpart: FENewtonStrategy, with the part of FENewtonSolver
    that decides on reformations (QNInit, QNUpdate, ReformStiffness,
    m_bforceReform). `solve_step` keeps the line search, the convergence
    check and the contact step rule.

    Args:
        linear_solver: The method of solvers/linear/warp_linear.py.
    """

    name = ""
    #: FEBio's loop wholly: a step below lsmin or a growing energy norm is
    #: not converged and forces a reformation (with the reference norms
    #: reset), and max_residual is checked. False for the default full
    #: Newton, which keeps the convergence check it had before strategies.
    febio_rules = True
    #: Updates allowed between reformations; 0 reforms at every step start.
    max_ups = 0

    def __init__(self, linear_solver: str = "auto"):
        self.linear_solver = linear_solver
        self.factors = None
        self.nups = 0  # updates since the last reformation (m_nups)
        self.nref = 0  # reformations in this time step (m_nref)
        # FEBio's m_bforceReform: set at the start of a run and after a
        # failed step (FENewtonSolver::Rewind).
        self.force_reform = True
        self._in_step = False
        # K times the prescribed increment as of the last reformation
        # (FEBio's m_Fd), which FEBio adds to the first right-hand side of a
        # step also when that step does not start with a reformation.
        self.Fd = None

    def begin_step(self, settings: NewtonSettings) -> bool:
        """Start a time step (the head of Quasin, and QNInit). Returns
        whether the stiffness is reformed before the first solve."""
        if self._in_step:
            # The step before did not converge: FEBio rewinds and reforms.
            self.force_reform = True
        self._in_step = True
        # The update count is not zeroed here: FESolidSolver2::Quasin leaves
        # m_nups alone, and only a reformation zeroes it. A step that keeps
        # the factors of the step before also keeps its updates and their
        # count, so the reformation at max_ups can fall inside it.
        self.nref = 0
        reform = settings.reform_each_time_step or self.max_ups == 0 or self.force_reform
        self.force_reform = False
        return reform

    def end_step(self) -> None:
        """The step converged."""
        self._in_step = False

    def after_augmentation(self) -> None:
        """An augmentation has not converged and the iteration goes on from
        a residual computed anew: FENewtonSolver::DoAugmentations calls the
        strategy's PreSolveUpdate there. Nothing for most strategies."""

    def reform(self, system: System, state: State) -> None:
        """Build the tangent at the current state and factor it
        (FENewtonSolver::ReformStiffness). The caller has checked max_refs."""
        with _Timer("seconds_assembly", system.device):
            system.tangent(state)
            A = system.constrained_matrix()
        self._take(A)
        self.nref += 1
        self.nups = 0
        self.Fd = None
        STATS["reformations"] += 1

    def _take(self, A) -> None:
        # "auto" becomes the method it stands for on the device of the matrix.
        self.linear_solver = resolve(self.linear_solver, A.values.device)
        self.factors = factor(A, self.linear_solver)

    def solve(self, rhs: wp.array):
        """The increment for the right-hand side `rhs`
        (FENewtonStrategy::SolveEquations). Returns (du, linear iterations)."""
        return self.factors.back_solve(rhs), self.factors.iterations

    #: True if `update` wants the direction du as the solve returned it,
    #: before the line search scaled it (the step taken is s du).
    needs_direction = False

    def update(self, s: float, D: wp.array, R0: wp.array, R1: wp.array, du: wp.array | None = None) -> bool:
        """After an iteration that did not converge: take a quasi-Newton
        update from the step taken D = s du, the right-hand side R0 it was
        solved for and the residual R1 after it (FENewtonStrategy::Update).
        Returns False if the stiffness is to be reformed instead."""
        return False


class FullNewton(Strategy):
    """The tangent reformed in every iteration, and solved with by `solve`
    of the linear solvers. The default of a run, and what this code did
    before it had strategies: the same calls in the same order, so results
    are unchanged to the last bit. Not FEBio's loop in two details, which
    full Newton rarely meets: a step below lsmin and a growing energy norm
    do not hold back convergence, and the reference norms are never reset.
    For FEBio's full Newton, use `strategy_from_settings` on an input with
    max_ups 0."""

    name = "newton"
    febio_rules = False
    #: The methods solved by `factor` and then `back_solve`: the same
    #: operations as `solve`, counted and timed apart. The others go through
    #: `solve` in one call: an iterative method would copy its matrix to
    #: keep it, and "cudss-reuse" decides there whether older factors serve
    #: as a preconditioner (cudss_reuse.py). A solver added by
    #: `warp_linear.register` is factored too.
    FACTORED = ("direct", "sparse", "cudss", "cudss-padded", "cudss-lazy")

    def _take(self, A) -> None:
        self.linear_solver = resolve(self.linear_solver, A.values.device)
        if self.linear_solver in self.FACTORED or is_registered(self.linear_solver):
            self.factors = factor(A, self.linear_solver)
        else:
            self.A = A

    def solve(self, rhs):
        if self.linear_solver in self.FACTORED or is_registered(self.linear_solver):
            return super().solve(rhs)
        with _Timer("seconds_linear", rhs.device):
            return solve(self.A, rhs, self.linear_solver)


class ModifiedNewton(Strategy):
    """FEBio's FEModifiedNewtonStrategy: the stiffness of the start of the
    step for the whole step, with no update. It is reformed within a step
    only where the loop forces it (lsmin, a growing energy norm). Checked
    against FEBio step by step on the shell patch (tests/test_quasi_newton.py,
    AgainstFebio)."""

    name = "modified Newton"

    def update(self, s, D, R0, R1, du=None) -> bool:
        return True


class BFGS(Strategy):
    """FEBio's BFGS strategy (BFGSSolver.cpp), which goes back to NIKE3D
    and to Matthies and Strang, "The solution of nonlinear finite element
    equations", Int. J. Numer. Meth. Engng 14 (1979).

    Between reformations the inverse of the stiffness is updated in product
    form. With the factors of K at hand and the pairs (v_i, w_i) of the
    updates since, a solve is

        x = (I + w_n v_n^T) ... (I + w_1 v_1^T) K^-1 (I + v_1 w_1^T) ... (I + v_n w_n^T) b

    so the pairs are applied to the right-hand side newest first, then one
    back substitution, then the pairs oldest first (SolveEquations). An
    update from the step D = s du, with G = R0 - R1 and H = s R0, stores

        v = -c H - G,    w = D / (D . G),    c = sqrt(|D . G / D . H|)

    and is refused, so that the stiffness is reformed, when max_ups is 0,
    when the update count has reached max_ups - 1, or when c exceeds cmax.
    As in FEBio, c uses the absolute value and there is no test that the
    update is positive definite (FEBio's is commented out).

    The pairs are two device arrays of shape (max_buffer_size, n). With
    cycle_buffer the oldest pair is overwritten once the buffer is full;
    without it, later updates are counted but not stored.

    A solve is a fixed sequence of launches with nothing read back: each
    inner product is written into a one-entry slice of a device array
    (`wp.utils.array_inner(..., out=)`, a reduction and not an atomic sum,
    so the same from run to run) and the vector update that follows reads
    it there. The iterative solvers of warp.optim.linear keep their scalars
    in device arrays in the same way, as read in Warp 1.19.0. Only the two
    inner products of an update come to the host, where the decision on
    cmax is made.

    Args:
        settings: max_ups, max_buffer_size, cycle_buffer and cmax.
        linear_solver: The method of solvers/linear/warp_linear.py.
    """

    name = "BFGS"

    def __init__(self, settings: NewtonSettings, linear_solver: str = "auto"):
        super().__init__(linear_solver)
        self.max_ups = settings.max_ups
        self.buffer = settings.max_buffer_size if settings.max_buffer_size > 0 else settings.max_ups
        self.cycle = settings.cycle_buffer
        self.cmax = settings.cmax
        self.V = self.W = self.G = self.H = None

    def _allocate(self, like: wp.array) -> None:
        n, device = like.shape[0], like.device
        if self.V is None or self.V.shape[1] != n or self.V.device != device:
            self.V = wp.zeros((self.buffer, n), dtype=vec3d, device=device)
            self.W = wp.zeros((self.buffer, n), dtype=vec3d, device=device)
            self.G = wp.zeros(n, dtype=vec3d, device=device)
            self.H = wp.zeros(n, dtype=vec3d, device=device)
            # The inner products of one solve, two per pair, and the two of
            # an update.
            self.coefficients = wp.zeros(2 * self.buffer, dtype=wp.float64, device=device)
            self.dg_dh = wp.zeros(2, dtype=wp.float64, device=device)

    def update(self, s, D, R0, R1, du=None) -> bool:
        if self.max_ups == 0:
            return False  # full Newton
        if self.nups >= self.max_ups - 1:
            return False
        self._allocate(D)
        n, device = D.shape[0], D.device
        with _Timer("seconds_update", device):
            wp.launch(_bfgs_g_and_h, dim=n, inputs=[R0, R1, s], outputs=[self.G, self.H], device=device)
            # Both inner products in one read.
            wp.utils.array_inner(D, self.G, out=self.dg_dh[0:1])
            wp.utils.array_inner(D, self.H, out=self.dg_dh[1:2])
            dg, dh = (float(v) for v in self.dg_dh.numpy())
            with np.errstate(divide="ignore", invalid="ignore"):
                c = float(np.sqrt(np.abs(np.float64(dg) / np.float64(dh))))
            # FEBio refuses c > cmax. Refused here too, where FEBio would
            # store a pair that is not a number: a c that is not a number
            # (D . G and D . H both zero), and D . G zero, which w = D / (D . G)
            # divides by.
            if not c <= self.cmax or dg == 0.0:
                return False
            if self.nups < self.buffer or self.cycle:
                k = self.nups % self.buffer
                wp.launch(
                    _bfgs_pair,
                    dim=n,
                    inputs=[D, self.G, self.H, c, 1.0 / dg],
                    outputs=[self.V[k], self.W[k]],
                    device=device,
                )
            self.nups += 1
        STATS["updates"] += 1
        return True

    def _pairs(self):
        """Buffer rows of the pairs in use, oldest first (SolveEquations)."""
        count = min(self.nups, self.buffer)
        first = self.nups % self.buffer if (self.nups > self.buffer and self.cycle) else 0
        return [(first + i) % self.buffer for i in range(count)]

    def solve(self, rhs):
        pairs = self._pairs()
        if not pairs:
            return super().solve(rhs)
        n, device = rhs.shape[0], rhs.device
        inner, coefficients, count = wp.utils.array_inner, self.coefficients, len(pairs)

        def add(a, b, x, y, slot):
            """y += (a . b) x, with the inner product kept on the device."""
            inner(a, b, out=coefficients[slot : slot + 1])
            wp.launch(_axpy_by, dim=n, inputs=[x, coefficients, slot], outputs=[y], device=device)

        with _Timer("seconds_update", device):
            tmp = wp.clone(rhs)
            for j, k in enumerate(reversed(pairs)):
                add(self.W[k], tmp, self.V[k], tmp, j)  # tmp += (w . tmp) v
        x, iterations = super().solve(tmp)
        with _Timer("seconds_update", device):
            for j, k in enumerate(pairs):
                add(self.V[k], x, self.W[k], x, count + j)  # x += (v . x) w
        return x, iterations


@wp.kernel
def _broyden_apply(
    D: wp.array(dtype=vec3d),
    R: wp.array(dtype=vec3d),
    rho: wp.array(dtype=wp.float64),
    pair: int,
    w: wp.array(dtype=wp.float64),
    slot: int,
    q: wp.array(dtype=vec3d),
):
    """q += rho[pair] w[slot] (D - R): one stored update applied to q, with
    w[slot] = D . q computed before (FEBroydenStrategy)."""
    i = wp.tid()
    g = rho[pair] * w[slot]
    q[i] = q[i] + g * (D[i] - R[i])


@wp.kernel
def _broyden_solution(
    q: wp.array(dtype=vec3d),
    D: wp.array(dtype=vec3d),
    R: wp.array(dtype=vec3d),
    rho: wp.array(dtype=wp.float64),
    pair: int,
    w: wp.array(dtype=wp.float64),
    slot: int,
    x: wp.array(dtype=vec3d),
):
    """x = q + rho[pair] w[slot] (D - R): the newest update, which leaves q
    as it is (FEBroydenStrategy::SolveEquations)."""
    i = wp.tid()
    g = w[slot] * rho[pair]
    x[i] = q[i] + g * (D[i] - R[i])


@wp.kernel
def _broyden_store(
    q: wp.array(dtype=vec3d),
    du: wp.array(dtype=vec3d),
    s: wp.float64,
    R: wp.array(dtype=vec3d),
    D: wp.array(dtype=vec3d),
):
    """R = q - du and D = -s du (FEBroydenStrategy::Update)."""
    i = wp.tid()
    R[i] = q[i] - du[i]
    D[i] = -s * du[i]


@wp.kernel
def _reciprocal(a: wp.array(dtype=wp.float64), slot: int, out: wp.array(dtype=wp.float64), pair: int):
    out[pair] = wp.float64(1.0) / a[slot]


class Broyden(Strategy):
    """FEBio's Broyden strategy (FEBroydenStrategy.cpp), for a stiffness
    that is not symmetric.

    The inverse of the stiffness is updated so that it maps the change of
    the residual of the last step to that step (Broyden's update of the
    inverse). With H the inverse before the update, d = s du the step taken
    and G = R0 - R1,

        H_new = H + (d - H G) d^T H / (d^T H G)

    FEBio stores it as two vectors and a number per update,

        R = q - du,    D = -s du,    rho = 1 / (D . R),    q = H R1

    since then H_new b = (I + rho (D - R) D^T) H b. A solve for the next
    right-hand side, which is R1, starts from the q the update left and
    applies the newest update only. So an update costs one back
    substitution and the solve after it none; FEBio's form does not solve
    for any other right-hand side between updates, and neither does this.

    An update is refused, so that the stiffness is reformed, when max_ups
    is 0 or the update count has reached max_ups - 1. Unlike BFGS there is
    no test on cmax (the parameter is read and not used by FEBio's class).
    The update vectors are two device arrays of shape (max_buffer_size, n),
    cycled as in FEBio, and the inner products stay on the device.

    Args:
        settings: max_ups, max_buffer_size and cycle_buffer.
        linear_solver: The method of solvers/linear/warp_linear.py.
    """

    name = "Broyden"
    needs_direction = True

    def __init__(self, settings: NewtonSettings, linear_solver: str = "auto"):
        super().__init__(linear_solver)
        self.max_ups = settings.max_ups
        self.buffer = settings.max_buffer_size if settings.max_buffer_size > 0 else settings.max_ups
        self.cycle = settings.cycle_buffer
        self.R = self.D = self.q = None
        # FEBio's m_bnewStep: set at the start of a step (PreSolveUpdate),
        # cleared by the first solve. A solve that finds it set with updates
        # in store builds q anew from its right-hand side.
        self.new_step = True

    def begin_step(self, settings: NewtonSettings) -> bool:
        self.new_step = True
        return super().begin_step(settings)

    def after_augmentation(self) -> None:
        # FEBroydenStrategy::PreSolveUpdate: the next solve builds q anew
        # from its right-hand side.
        self.new_step = True

    def _allocate(self, like: wp.array) -> None:
        n, device = like.shape[0], like.device
        if self.R is None or self.R.shape[1] != n or self.R.device != device:
            self.R = wp.zeros((self.buffer, n), dtype=vec3d, device=device)
            self.D = wp.zeros((self.buffer, n), dtype=vec3d, device=device)
            self.rho = wp.zeros(self.buffer, dtype=wp.float64, device=device)
            self.w = wp.zeros(self.buffer + 1, dtype=wp.float64, device=device)

    def _apply(self, pairs, q) -> None:
        """q <- (I + rho (D - R) D^T) q for each of `pairs`, in order."""
        n, device = q.shape[0], q.device
        for j, k in enumerate(pairs):
            wp.utils.array_inner(self.D[k], q, out=self.w[j : j + 1])
            wp.launch(
                _broyden_apply, dim=n, inputs=[self.D[k], self.R[k], self.rho, k, self.w, j], outputs=[q], device=device
            )

    def update(self, s, D, R0, R1, du=None) -> bool:
        if self.max_ups == 0:
            return False  # full Newton
        if self.nups >= self.max_ups - 1:
            return False
        self._allocate(R1)
        n, device, m = R1.shape[0], R1.device, self.buffer
        # q = K^-1 R1 with the factors at hand: one back substitution.
        self.q, _ = Strategy.solve(self, R1)
        with _Timer("seconds_update", device):
            if self.nups < m or self.cycle:
                # The updates in store, oldest first; once the buffer is
                # full, without the oldest, whose place the new one takes.
                count = m - 1 if self.nups >= m else self.nups
                first = (self.nups + 1) % m if self.nups >= m else 0
                slot = self.nups % m if self.nups >= m else self.nups
                self._apply([(first + j) % m for j in range(count)], self.q)
                wp.launch(
                    _broyden_store, dim=n, inputs=[self.q, du, s], outputs=[self.R[slot], self.D[slot]], device=device
                )
                wp.utils.array_inner(self.D[slot], self.R[slot], out=self.w[m : m + 1])
                wp.launch(_reciprocal, dim=1, inputs=[self.w, m], outputs=[self.rho, slot], device=device)
            self.nups += 1
        STATS["updates"] += 1
        return True

    def solve(self, rhs):
        if self.nups == 0:
            self.new_step = False
            return super().solve(rhs)
        n, device, m = rhs.shape[0], rhs.device, self.buffer
        count = min(self.nups, m)
        first, newest = 0, count - 1
        if self.nups > m and self.cycle:
            first, newest = self.nups % m, (self.nups - 1) % m
        if self.new_step:
            self.q, _ = super().solve(rhs)
            with _Timer("seconds_update", device):
                self._apply([(first + j) % m for j in range(count - 1)], self.q)
            self.new_step = False
        with _Timer("seconds_update", device):
            x = wp.empty(n, dtype=vec3d, device=device)
            wp.utils.array_inner(self.D[newest], self.q, out=self.w[m : m + 1])
            wp.launch(
                _broyden_solution,
                dim=n,
                inputs=[self.q, self.D[newest], self.R[newest], self.rho, newest, self.w, m],
                outputs=[x],
                device=device,
            )
        return x, 1


def strategy_from_settings(settings: NewtonSettings, linear_solver: str = "auto") -> Strategy:
    """The strategy the input asks for in `qn_method`, as FEBio runs it
    (the run's choice nonlinear="input")."""
    method = settings.qn_method
    if method == "BFGS":
        return BFGS(settings, linear_solver)
    if method == "Broyden":
        return Broyden(settings, linear_solver)
    if method == "full Newton":
        # FEFullNewtonStrategy: every update refused. BFGS with max_ups 0.
        full = BFGS(settings, linear_solver)
        full.max_ups, full.name = 0, method
        return full
    if method == "modified Newton":
        return ModifiedNewton(linear_solver)
    raise NotImplementedError(
        f'qn_method "{method}" is not built; nonlinear="input" follows {", ".join(QN_METHODS)}. '
        'With nonlinear="newton" the input runs with full Newton'
    )


def _augments(term) -> bool:
    """Whether a term defines its own `augment` (Term.augment is the default
    that has nothing to augment) and has it on: a term may say it has not
    (`augmenting` False, as a three-field domain with `laugon` 0), and is
    then left out of the augmentations, as FEBio leaves such a domain."""
    return type(term).augment is not Term.augment and getattr(term, "augmenting", True)


def solve_step(
    system: System,
    state0: State,
    time: float,
    settings: NewtonSettings,
    linear_solver: str = "auto",
    say=None,
    strategy: Strategy | None = None,
):
    """One time step from the converged `state0` to `time`.

    `strategy` is the run's Strategy object, which keeps factors and its
    request for a reformation from one step to the next; without one, the
    step is solved by full Newton with `linear_solver`.

    Returns (state, iterations). Raises SolveError if the step fails; the
    caller keeps `state0`, and returns the terms to the last converged state
    with `roll_back` (analysis/steps.py), whatever failed.
    """
    if strategy is None:
        strategy = FullNewton(linear_solver)
    # The system's device is made current for the step, so that nothing in
    # it depends on which device happens to be current: the reductions of
    # the strategy and of the convergence norms take no device argument.
    # (A probe with Warp 1.19.0 gave the right values with another device
    # current, so this is a precaution and not a known need;
    # tests/test_quasi_newton.py, CurrentDevice, checks the property.)
    # A failed attempt keeps the cuDSS solvers of this size (a failed
    # factorization or solve has dropped its own, cudss.discard): with the
    # matching off (cudss.MATCHING) an analysis does not depend on the values
    # it saw, so one made on a singular matrix serves the regular matrix of
    # the retry (docs/design/linear_solve.md).
    with wp.ScopedDevice(system.device):
        return _solve_step(system, state0, time, settings, say or (lambda *_: None), strategy)


def _solve_step(system: System, state0: State, time: float, settings: NewtonSettings, say, strategy: Strategy):
    """One time step, in the stages of FEBio's FESolidSolver2::Quasin:

    1. PrepStep: the predictor of velocity and acceleration (in a static
       step only where the state has them), the increments of the prescribed
       components, `begin_time_step` of the terms.
    2. QNInit: the stiffness if the strategy asks for it, the first residual
       R = F_external - F_internal, less K times the prescribed increment
       (without a reformation that term is as the last one left it, m_Fd).
    3. Per iteration: solve for du with the strategy's factors and updates;
       the line search (DoLineSearch), whose trials move the model; the
       total increment (UpdateIncrements); the norms and convergence tests.
    4. Converged: DoAugmentations, and on from the new residual unless all
       of them have converged too; then the terms commit.
    5. Not converged: QNUpdate, an update of the strategy or a reformation.

    Not FEBio's: the cap on a rotation in one iterate (the increment is
    scaled), the limit R_out on a move (the attempt fails), the bracketing
    line search, and `Fault`. With a strategy that is not FEBio's
    (`febio_rules` False) the rules on lsmin, a growing energy norm and
    max_residual do not apply.
    """
    device, n, fields = system.device, system.n, system.fields
    STATS["attempt_iterations"] = 0
    # A failure made on request (`Fault`): None in a run.
    fault = settings.fault if settings.fault is not None and settings.fault.arm() else None
    if fault is not None and fault.iteration is None:
        fault.fired = True
        raise SolveError(f"a fault made on request ({fault.kind}) before the attempt at time {time:g}")
    faulted = (lambda kind, it: fault.fires(kind, it)) if fault is not None else (lambda kind, it: False)
    inner = wp.utils.array_inner
    dynamic = system.time_integration is not None and state0.v is not None
    if dynamic:
        # Velocity and acceleration follow the displacement after every
        # change of it (FESolidSolver2::UpdateKinematics), starting with the
        # displacement unchanged (PrepStep).
        from ...analysis.dynamics import new_dynamic_state, update_kinematics

        state = new_dynamic_state(system, state0, time)
        u = state.u
        kinematics = lambda: update_kinematics(system, state, state0)
    else:
        # The entries the time step starts from: those of the last state,
        # but for beam rotations, which FEBio carries as a composed total
        # (`_rotation_totals`).
        again = state0.rotation_total is None or time == state0.time  # `equilibrate`: no time step
        u = wp.clone(state0.u if again else state0.rotation_total)
        # dt: FEBio's stiffness of a body force divides by the time increment
        # in a static step too (System.tangent).
        state = State(time, u, dt=time - state0.time)
        kinematics = lambda: None
        if state0.v is not None:
            # A static step after a dynamic one: FEBio's nodes keep a
            # velocity and an acceleration, which its predictor changes
            # once per time step and nothing corrects.
            from ...analysis.dynamics import static_predictor

            static_predictor(system, state, state0)
    u_start = wp.clone(u)

    # Prescribed components: target values at this time, and their increment.
    target = wp.array(fields.prescribed_values(system.model, time), dtype=vec3d, device=device)
    pmask = wp.array((fields.bc == PRESCRIBED).astype(np.float64), dtype=vec3d, device=device)
    du_p = wp.zeros(n, dtype=vec3d, device=device)
    wp.launch(
        _prescribed_increment,
        dim=n,
        inputs=[u, target, pmask],
        outputs=[du_p],
        device=device,
    )
    # Nodes of a rigid body that the input moves are prescribed too.
    rigid_acting = fields.rigid_acting()
    any_prescribed = bool(fields.prescribed) or bool(rigid_acting)
    # The increment the first right-hand side takes, K du. For the nodes of
    # a rigid body FEBio takes it linear in the rotation increment, while
    # the nodes move by the rotation itself (FieldTable.rigid_first_increments).
    du_first = du_p
    if rigid_acting:
        host = du_p.numpy().copy()
        for entries, increment in fields.rigid_first_increments(system.model, state0.step, state0.time, time):
            host[entries] = increment
        du_first = wp.array(host, dtype=vec3d, device=device)

    Ui = wp.zeros(n, dtype=vec3d, device=device)  # total increment of this step
    # Terms with history at their points start the time step (a beam), and
    # are told of every increment: of each one tried, and of the one taken
    # (FEDomain::IncrementalUpdate, which FESolidSolver2 calls from Update
    # and from UpdateIncrements).
    for term in system.terms:
        term.begin_time_step()
    incremental = [t for t in system.terms if hasattr(t, "incremental_update")]
    is_rotation = system.is_rotation
    # FEBio's total of a beam rotation before this time step (m_Ut), which
    # the total after it is composed from.
    total_start = u_start if state0.rotation_total is None else state0.rotation_total
    moves = [t.max_move for t in system.terms if getattr(t, "max_move", None) is not None]
    max_move = min(moves) if moves else None
    # A limit on the rotation of a node in one iterate, of a term that keeps
    # the total rotation vector as its unknown (the invariant beam; not
    # FEBio's). Path only: the converged states are those of the residual.
    capped = [t for t in system.terms if getattr(t, "rotation_cap", None)]
    rotation_cap = min(t.rotation_cap for t in capped) if capped else None
    if capped:
        cap_rows = wp.array(np.unique(np.concatenate([t.rotation_rows for t in capped])), dtype=wp.int32, device=device)

    # The squared norm of the first iteration's increment, once it is known.
    first_increment = []

    def reform(fail=False):
        # FENewtonSolver::ReformStiffness: at most max_refs in one time step.
        # `fail`: the limit reached on request (`Fault`).
        # The caller returns the terms to the last converged state, as after
        # any failure (analysis/steps.py, roll_back).
        if fail or strategy.nref >= settings.max_refs:
            err = SolveError(f"no convergence at time {time:g} in {settings.max_refs} reformations")
            if first_increment:
                # For the message of a time step at rest (analysis/steps.py,
                # `at_rest_note`): the norm of the first iteration's increment
                # and of the displacement the attempt started from. Taken
                # here, after the attempt has failed; nothing of the
                # iteration reads them.
                err.first_increment = float(np.sqrt(first_increment[0]))
                err.displacement_norm = float(np.sqrt(inner(u_start, u_start)))
            raise err
        strategy.reform(system, state)

    def evaluate_residual():
        with _Timer("seconds_residual", device):
            kinematics()
            system.update(state)
            STATS["residual_evaluations"] += 1
            return system.residual(state)

    # QNInit: the stiffness if this step starts with a reformation, and the
    # first residual. (FEBio forms the stiffness first; both are taken at
    # the same state, so the order does not matter here.)
    reform_first = strategy.begin_step(settings)
    # The increment the dependent entries have to make of their own at the
    # start of this time step (a linear constraint with an offset that is
    # not zero: FELinearConstraintManager::PrepStep), carried to the first
    # right-hand side as a prescribed increment is. None without one.
    lifts = [t.first_lift(u, time) for t in system.terms if hasattr(t, "first_lift")]
    lift = next((x for x in lifts if x is not None), None)
    state.newton_iteration = 0
    R = evaluate_residual()
    if reform_first:
        reform()
        if any_prescribed or lift is not None:
            # FEBio moves K * (prescribed increment) to the right-hand side.
            system.apply_tangent(du_first, R, alpha=-1.0, lift=lift)
            if not (settings.reform_each_time_step or strategy.max_ups == 0):
                # Kept for a later step that does not start with a
                # reformation: FEBio's m_Fd stays as the last reformation
                # left it and is added to that step's first right-hand side.
                strategy.Fd = wp.zeros(n, dtype=vec3d, device=device)
                system.apply_tangent(du_first, strategy.Fd, alpha=-1.0, lift=lift)
    elif (any_prescribed or lift is not None) and strategy.Fd is not None:
        wp.launch(_add, dim=n, inputs=[R, strategy.Fd], device=device)
    system.mask(R)
    normRi = normEi = normEm = 0.0
    it = 0
    # Augmentations made after a converged iteration: what the system
    # lists that is not a term (System.augmentations: a prestrain
    # constraint), and every term that acts in this analysis step and
    # defines `Term.augment` (a constraint, an interface or a connector
    # with augmented Lagrangian). `system.terms` holds the acting terms, as
    # FEBio asks IsActive() before it calls Augment.
    augmentations = [*getattr(system, "augmentations", ()), *(t for t in system.terms if _augments(t))]
    naug = 0
    while True:
        state.newton_iteration = STATS["attempt_iterations"] = it
        if faulted("max_refs", it):
            reform(fail=True)
        rhs = R  # the right-hand side of this iteration: FEBio's R0
        du, linear_iterations = strategy.solve(rhs)
        system.mask(du)
        alpha, solved = 1.0, None  # the cap's scaling of this iterate, and du as solved
        if rotation_cap is not None and cap_rows.shape[0]:
            # An increment that turns a node of such a term by more than the
            # cap is scaled as a whole to it, before the line search, as if
            # the solve had returned it: at a far iterate the exact tangent of
            # that beam can be indefinite and return its near-null mode
            # amplified (docs/design/beams.md, Robustness). One number comes
            # back to the host.
            turned = wp.zeros(1, dtype=wp.float64, device=device)
            wp.launch(_largest_on_rows, dim=cap_rows.shape[0], inputs=[du, cap_rows], outputs=[turned], device=device)
            largest = float(np.sqrt(turned.numpy()[0]))
            if largest > rotation_cap:
                alpha = rotation_cap / largest
                if strategy.needs_direction:
                    solved = wp.clone(du)  # the secant updates read the direction as solved
                wp.launch(_scale, dim=n, inputs=[du, alpha], device=device)
                say(f"   rotation increment {largest:.3g} rad capped to {rotation_cap:g}")
        if max_move is not None:
            # A rule of the contact potential made a rule of the step: no
            # node moves farther than R_out in one iterate, or a point could
            # pass through a surface unseen. The step is rejected and cut.
            # Not a rule of FEBio: only the interfaces that have it give a
            # limit (the smooth contact potential, and every contact potential
            # of a run built with contact_step_limit="R_out").
            # One number comes back to the host, not the increment.
            moved = wp.zeros(1, dtype=wp.float64, device=device)
            wp.launch(_largest_move, dim=n, inputs=[du], outputs=[moved], device=device)
            largest = float(np.sqrt(moved.numpy()[0]))
            if largest > max_move:
                raise SolveError(f"a node moved {largest:.3g} in one iterate, more than R_out {max_move:g}")
        if faulted("R_out", it):
            raise SolveError(
                f"a node moved farther than R_out in one iterate (a fault made on request at time {time:g})"
            )
        if it == 0:
            normRi, normEi = inner(rhs, rhs), abs(inner(du, rhs))
            normEm = normEi
            _apply_increment(system, u, du_p)

        # The step along du: FEBio's line search, or the full step with
        # lstol = 0. Each trial moves the model to u + s du and evaluates
        # the residual there, so the model is left at the step taken.
        u_base = wp.clone(u)
        trial = {}

        def evaluate(s, u_base=u_base, du=du, trial=trial, first=(it == 0)):
            wp.launch(_set_scaled_sum, dim=n, inputs=[u_base, du, s], outputs=[u], device=device)
            if dynamic and is_rotation is not None:
                wp.launch(
                    _dynamic_rotations,
                    dim=n,
                    inputs=[is_rotation, system.free, du, s, Ui, u_start],
                    outputs=[u, state.rotation_increment],
                    device=device,
                )
            for term in incremental:
                term.incremental_update(du, s, False, first, system.free, u_start, u)
            trial["R1"] = evaluate_residual()
            system.mask(trial["R1"])
            return inner(du, trial["R1"])

        if settings.lstol > 0:
            search = bracket_line_search if settings.line_search == "bracket" else line_search
            step = search(settings, inner(du, rhs), evaluate)
        else:
            step = 1.0
            evaluate(step)
        R1 = trial["R1"]
        direction = du if solved is None else solved
        if step != 1.0:
            if strategy.needs_direction and solved is None:
                direction = wp.clone(du)  # the direction as solved for
            wp.launch(_scale, dim=n, inputs=[du, step], device=device)  # du is now the step taken
        if is_rotation is None:
            _apply_increment(system, Ui, du)
        else:
            Ui_before = wp.clone(Ui)
            _apply_increment(system, Ui, du)
            wp.launch(
                _compose_rotations,
                dim=n,
                inputs=[is_rotation, system.free, du, Ui_before, u_start, int(dynamic)],
                outputs=[Ui, u],
                device=device,
            )
        # The increment taken, for the terms that keep it (du is scaled).
        for term in incremental:
            term.incremental_update(du, 1.0, True, it == 0, system.free, u_start, u)
            # A term whose unknowns do not add writes the total increment
            # of the time step as FEBio's solution vector holds it, since
            # the convergence norms count it (a rigid body: its rotation
            # increments are composed, FERigidSolverNew::UpdateIncrements).
            if hasattr(term, "write_total_increment"):
                term.write_total_increment(Ui)
        # FESolidSolver2::Quasin: the solution norm of the scaled increment,
        # the energy norm |ls (ui . R1)|.
        normR1, normu, normU = inner(R1, R1), inner(du, du), inner(Ui, Ui)
        normE1 = abs(inner(du, R1))
        if not first_increment:
            first_increment.append(normu)
        if not (np.isfinite(normR1) and np.isfinite(normu)) or faulted("non-finite", it):
            raise SolveError("non-finite residual or solution")
        ok = True
        if settings.rtol > 0 and normR1 > settings.rtol * normRi:
            ok = False
        if settings.dtol > 0 and normu > settings.dtol**2 * normU:
            ok = False
        if settings.etol > 0 and normE1 > settings.etol * normEi:
            ok = False
        if strategy.febio_rules:
            # Also not converged: a line search step below lsmin, and an
            # energy norm above its largest value so far.
            if settings.lstol > 0 and step < settings.lsmin:
                ok = False
            if settings.diverge_reform and normE1 > normEm:
                ok = False
        if not ok and normR1 < settings.min_residual:
            ok = True
        # The two rules of this code come after FEBio's min_residual, so that
        # what they refuse is refused whatever the residual.
        if settings.line_search == "bracket" and settings.lstol > 0 and step < settings.lsmin:
            # The bracketing search can return a step below lsmin (a wall
            # close ahead), which FEBio's replaces by 0.5: never taken as
            # converged, whatever the strategy (bracket_line_search).
            ok = False
        if alpha < 1.0:
            # A capped iterate is never taken as converged: its norms are of
            # the scaled increment, and the states are to be roots.
            ok = False
        STATS["iterations"] += 1
        say(
            f"  time {time:.6g} iteration {it + 1}: R {normR1:.6e} E {normE1:.6e} "
            f"u {normu:.6e} linear {linear_iterations} step {step:.6f}"
            + (f" updates {strategy.nups} reformations {strategy.nref}" if strategy.febio_rules else "")
        )
        if ok and augmentations:
            # FENewtonSolver::DoAugmentations: the step has converged; every
            # augmentation is made, and unless all of them have converged
            # too the iteration goes on from the residual of the updated
            # model, with the reformation count of the step back at zero.
            # The reference norms of the first iteration stay.
            done = [a.augment(state, naug) for a in augmentations]
            say(f"  time {time:.6g} augmentation {naug + 1}: " + ("converged" if all(done) else "not converged"))
            naug += 1
            strategy.nref = 0
            if not all(done):
                R = evaluate_residual()
                system.mask(R)
                strategy.after_augmentation()
                # FEBio reforms here with full Newton (max_ups 0) or with
                # reform_augment; a strategy that is not FEBio's reforms always.
                if not strategy.febio_rules or strategy.max_ups == 0 or settings.reform_augment:
                    reform()
                it += 1
                continue
        if ok:
            for term in system.terms:
                term.commit(None)
            # And what is augmented that is not a term (a prestrain
            # constraint), for `roll_back` (analysis/steps.py).
            for augmented in getattr(system, "augmentations", ()):
                augmented.commit(None)
            strategy.end_step()
            if is_rotation is not None:
                state.rotation_total = wp.zeros(n, dtype=vec3d, device=device)
                wp.launch(
                    _rotation_totals,
                    dim=n,
                    inputs=[is_rotation, system.free, Ui, total_start, u],
                    outputs=[state.rotation_total],
                    device=device,
                )
            STATS["attempt_iterations"] = it + 1
            return state, it + 1
        if (strategy.febio_rules and settings.max_residual > 0 and normR1 >= settings.max_residual) or faulted(
            "max_residual", it
        ):
            raise SolveError(f"the residual norm {normR1:.3e} exceeds max_residual {settings.max_residual:g}")
        # Not converged: an update of the strategy, or a reformation
        # (the end of the loop of Quasin, and QNUpdate).
        force = False
        if strategy.febio_rules:
            if step < settings.lsmin:
                say("  zero linestep size: the stiffness is reformed")
                force = True
            elif settings.diverge_reform and normE1 > normEm:
                # The reference norms restart from this iterate.
                say("  the energy norm grows: the stiffness is reformed")
                normEm = normEi = normE1
                normRi = normR1
                force = True
        # The step taken is step * alpha of the direction as solved.
        if force or not strategy.update(step * alpha, du, rhs, R1, direction):
            reform()
        R = R1
        it += 1
