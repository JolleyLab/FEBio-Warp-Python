"""Terms, and the system that sums them into a residual and a block matrix.

docs/design/run_path.md, sections 3 and 4.

FEBio counterpart
    FESolidSolver2::Residual loops over the domains (internal forces), the
    model loads, and the contact interfaces, and FESolidSolver2::StiffnessMatrix
    makes the same passes into FEGlobalMatrix.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESolidSolver2.cpp

Same as FEBio
    The residual is F_external - F_internal. The tangent K is the derivative
    of the internal force minus that of the external force, K = -dR/du.

Different, and why
    The solver does not know what kinds of things contribute. Everything is a
    `Term` (the calls of `contracts.PhysicsTerm`, plus `update`), so a domain,
    a pressure load, a set of springs and a contact interface are summed by
    the same loop. Terms write into one device residual of 3-vectors and
    append 3x3 blocks to one triplet list; the matrix is built once from
    those on the device (full assembly).

Built for the device
    The block list has a fixed size and fixed (row, column) pairs for a given
    mesh, so the system owns one buffer and every term writes its blocks
    into its own slice of it; nothing is gathered on the host. The sparsity
    is analysed once: warp.sparse builds a map from triplets to matrix
    blocks (bsr_set_from_triplets, build_mapping) and each later iteration
    only refills values through it (bsr_set_from_mapped_values).

What a term must keep to for differentiation
    `update` and `residual` are launched under a `wp.Tape` by the adjoint
    (sensitivity/adjoint.py). Kernels they launch must therefore be written
    for reverse mode: no array element written twice, fixed loop bounds.
    `linearize` is never taped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..contact.pattern import carry_zero_blocks
from ..discretization.fields import FieldTable
from ..materials.status import NEGATIVE_JACOBIAN, OK
from .node_positions import KEY, NodePositions

vec3d = wp.vec3d
mat33d = wp.mat33d


#: Default of System.damping_tangent. See there, and decision D4 of
#: docs/design/dynamics.md for what was measured.
DAMPING_TANGENT = "febio"
DAMPING_TANGENTS = ("febio", "febio-4.13", "consistent", "exact")


class SolveError(RuntimeError):
    """A step failed where FEBio would throw (negative Jacobian, no convergence)."""


@dataclass
class RestartRecord:
    """What a converged State needs, beside its arrays, for a run to continue
    from it as if it had not stopped (docs/design/restart.md, section 3).

    FEBio counterpart: the parts of its dump file that are not nodal or
    material point data: FEAnalysis::Serialize (m_ntimesteps, m_tend),
    FESolver::Serialize (m_niter) and FETimeStepController::Serialize
    (m_dtp, m_ddt, m_next_must, m_mp_toff). Taken where FEBio writes its dump: after
    the time step converged and before the time step controller chooses the
    next step size, which a restart then asks for again (FEAnalysis::Solve).
    """

    completed: int = 0  # time steps completed in the analysis step (m_ntimesteps)
    iterations: int = 0  # Newton iterations of the last time step (m_niter)
    step_end: float = 0.0  # end time of the analysis step (m_tend)
    # Values of the time step controller (analysis/static.py), by attribute
    # name; None for a step without one, and for the state at time zero.
    controller: dict | None = None
    # History of the terms that have any, {restart key: {key: host array}}
    # (Term.restart_data; System.restart_keys: the term's name, numbered
    # from the second of one name).
    terms: dict = field(default_factory=dict)
    # The displacements that the prescribed conditions with `relative` of
    # the analysis step took when the step started, {position of the
    # condition among those of the step: host array}
    # (FieldTable.offsets; FEBio: m_rval of FEPrescribedNodeSet and
    # FEPrescribedSurface, which it serializes).
    offsets: dict = field(default_factory=dict)
    # Solved again by `equilibrate` (analysis/restart.py) and not by a time
    # step of a run: such a State at time zero is not the one a run begins
    # with (sensitivity/over_steps.py, `begins_the_run`).
    equilibrated: bool = False
    # The rigid outputs that lean on the time step before, {name: host
    # array} (output/rigid_data.py, `record`); empty where none is asked for.
    rigid_outputs: dict = field(default_factory=dict)


@dataclass
class State:
    """The solution at one time, on the device.

    FEBio keeps this on nodes and material points. Here it is separate from
    the model, so several states can exist for one compiled system (output
    history; forward and adjoint solves). `u` holds one 3-vector per entry of
    the field table.
    """

    time: float
    u: wp.array  # (n_entries,) vec3d
    # Dynamic steps only (analysis/dynamics.py); None in a static step.
    v: wp.array | None = None  # velocity
    a: wp.array | None = None  # acceleration
    a_mass: wp.array | None = None  # alpha_m a + (1 - alpha_m) a_n, what the inertial force acts on
    dt: float = 0.0  # the step that led to this state
    # Index of the analysis step the state was solved in (System.set_step).
    # Every gradient entry sets the system to it before it linearizes, so a
    # State made by hand for a later step must carry it.
    step: int = 0
    # Set by `run` on the States it keeps: what `run(system, start=state)`
    # needs to continue from this one.
    restart: RestartRecord | None = None
    # A converged State of a model with history at integration points
    # (materials/history.py): {term name: (start, end)}, the committed
    # history the time step started from and the one it ended with, as
    # references to device arrays that are never written again. With the
    # first the State can be evaluated again on its own (an output, a
    # reverse sweep); the second is the first of the next State. Empty for
    # the state at time zero and for a model without history.
    history: dict = field(default_factory=dict)
    # A model with beams only: the entries the next time step starts from,
    # which differ from `u` at the rotation of a beam node after a time step
    # that turns it about another axis, or past 2 pi
    # (solvers/nonlinear/newton.py, `_rotation_totals`). None otherwise, and
    # then `u` is what it starts from.
    rotation_total: wp.array | None = None
    # A dynamic step of a model with beams: the rotation each rotation entry
    # has turned by since the start of the time step, as a rotation vector
    # (FEBio's rn in FESolidSolver2::UpdateKinematics). The angular velocity
    # and acceleration of the entry follow from it (analysis/dynamics.py).
    rotation_increment: wp.array | None = None
    # A dynamic step with alpha_f below 1 (generalized alpha; FEBio's rhoi
    # above 0, or its alpha below 1): what the domains FEBio evaluates at the
    # intermediate configuration read (analysis/dynamics.py, `interpolate`).
    # With alpha_f = 1 the arrays are None and every term reads `u` and `v`,
    # as before these fields existed.
    alpha_f: float = 1.0
    u_alpha: wp.array | None = None  # alpha_f u + (1 - alpha_f) u_n
    v_alpha: wp.array | None = None  # alpha_f v + (1 - alpha_f) v_n
    # alpha_f = 1/2 only (the midpoint rule), for FEBio's stress correction
    # that conserves energy: the displacement the time step started from,
    # and whether FEBio holds the strain energy of that state (it does once
    # a time step at alpha_f = 1/2 has converged; before that its stored
    # value is zero). elements/brick_domain.py, `update_midpoint`.
    u_previous: wp.array | None = None
    energy_reference: bool = False

    @property
    def domain_u(self) -> wp.array:
        """The displacement a domain is evaluated at: FEBio's
        alpha_f x_t + (1 - alpha_f) x_p (FESolidDomain::GetCurrentNodalCoordinates
        with alpha), which is the end of the time step when alpha_f = 1."""
        return self.u if self.u_alpha is None else self.u_alpha

    @property
    def domain_v(self) -> wp.array | None:
        """The velocity a body force reads at a material point
        (FEElasticMaterialPoint::m_v): alpha_f v + (1 - alpha_f) v_n."""
        return self.v if self.v_alpha is None else self.v_alpha

    # A static step that follows a dynamic one (analysis/dynamics.py,
    # `static_predictor`): `v` and `a` are then FEBio's nodal values, which
    # its predictor goes on changing, and this is the velocity its solid and
    # shell material points keep from the last dynamic time step, which a
    # `mass damping` load of the static step reads. None in every other State.
    v_material: wp.array | None = None
    # The same for the acceleration of those material points
    # (FEElasticMaterialPoint::m_a, alpha_m a + (1 - alpha_m) a_n of the last
    # dynamic update): the plot variable "acceleration" of the static step
    # reads it (output/registry.py). None where `v_material` is None.
    a_material: wp.array | None = None
    # The Newton iteration of the time step this State is an iterate of,
    # from 0 (FEBio's m_niter, as FENewtonSolver::Quasin counts it: 0 for
    # the first residual and the line search of the first iteration, and
    # not reset by an augmentation). Set by the Newton loop; read by the
    # edge contact's `seg_up`.
    newton_iteration: int = 0
    # The first State a continued run keeps (`run(system, start=...)`): the
    # step and the time of the State it was started from, which is not in the
    # run's list. The sweeps over a run refuse a list that begins here: its
    # first time step is missing (sensitivity/over_steps.py). None elsewhere.
    follows: tuple | None = None

    def at(self, u: wp.array, **fields) -> State:
        """This State at other displacements: the same time, step size and
        analysis step, and the same history, so that a term whose material
        has history evaluates it from where this State's time step started.
        For a perturbed or a taped copy of a converged State (a tangent
        check, a reverse pass). `fields` sets v, a and a_mass, which a copy
        of a dynamic State computes again from `u`."""
        return State(self.time, u, dt=self.dt, step=self.step, history=self.history, **fields)


@dataclass
class DampingLoad:
    """One `mass damping` load as the system holds it.

    FEBio counterpart: FEMassDamping, a body force C v per unit mass on the
    domains of its element set. Its C may follow a load curve, as any FEBio
    parameter may: the value in use is C times the curve value at the time
    being solved.

    C is a device array of one number, so it can carry a gradient; the curve
    value is a factor beside it, set at every `System.update`.
    """

    name: str
    C: wp.array  # (1,) the parameter, the value of the input
    coefficient: wp.array  # (block_count,) the mass on the blocks the load acts on, zero elsewhere
    newton: wp.array  # the same with FEBio's sign per domain, for the Newton tangent "febio-4.13"
    # 1 on the blocks the load acts on and 0 elsewhere, and the same with
    # FEBio's sign per domain: `coefficient` and `newton` are these times the
    # mass, formed again when the mass follows a parameter (refresh_mass).
    on: wp.array | None = None
    on_signed: wp.array | None = None
    load_controller: Any = None  # the load curve of C, or None
    factor: float = field(default=1.0)  # the curve value at the last update
    # Indices of the analysis steps in which the load acts; None for every
    # step (a load at the top level of the input).
    steps: tuple | None = None


class BlockTangent:
    """A term's tangent as 3x3 blocks: the TangentOperator of contracts.py.
    The arrays are the term's slice of the system's block buffer, so the
    blocks are already where the global matrix is built from."""

    def __init__(self, n: int, rows: wp.array, cols: wp.array, vals: wp.array):
        self.n, self.rows, self.cols, self.vals = n, rows, cols, vals
        self._matrix = None

    def matrix(self):
        if self._matrix is None:
            self._matrix = warp.sparse.bsr_from_triplets(
                self.n,
                self.n,
                self.rows,
                self.cols,
                self.vals,
                prune_numerical_zeros=False,
            )
        return self._matrix

    def apply(self, vector: wp.array, out: wp.array) -> None:
        warp.sparse.bsr_mv(self.matrix(), vector, out, alpha=1.0, beta=0.0)

    def apply_transpose(self, vector: wp.array, out: wp.array) -> None:
        warp.sparse.bsr_mv(warp.sparse.bsr_transposed(self.matrix()), vector, out, alpha=1.0, beta=0.0)


class Term:
    """Anything that adds to the residual and the tangent.

    The calls are those of `contracts.PhysicsTerm` (residual, linearize,
    commit, rollback) with `update` in front. Sign: FEBio's, residual =
    external - internal, so a domain subtracts its internal force and a load
    adds its load vector. `linearize` returns the term's contribution to
    K = -dR/du.
    """

    name: str = ""
    #: True for domains: the term's residual is (minus) an internal force.
    #: FEBio reports nodal reaction forces from the internal forces alone.
    internal: bool = False
    #: Sign with which FEBio's domain of this kind adds the stiffness of a
    #: body force to K (BodyForceStiffness). +1 for solids and trusses. The
    #: shell domain adds it with the opposite sign (see BrickDomain).
    body_force_stiffness_sign: float = 1.0
    #: Whether FEBio's domain of this kind scales the stiffness of a body
    #: force with alpha_f (FEElasticSolidDomain::BodyForceStiffness and
    #: FEElasticShellDomain::ElementBodyForceStiffness do, at e4df3f8;
    #: FELinearTrussDomain::BodyForceStiffness does not).
    body_force_stiffness_alpha_f: bool = True
    #: Whether FEBio's domain of this kind updates the velocity of its
    #: material points in a static step. FEElasticSolidDomain and
    #: FEElasticShellDomain do not (`m_update_dynamic` is false there), so a
    #: body force that reads it sees the velocity of the last dynamic time
    #: step; FE3FieldElasticSolidDomain and FELinearTrussDomain do, from
    #: the nodal velocity, which the predictor has changed.
    static_velocity_update: bool = False
    #: Number of 3x3 blocks the term contributes to the tangent. Fixed for
    #: the life of the system, with fixed (row, column) pairs.
    block_count: int = 0
    #: Indices of the analysis steps in which the term acts, or None for
    #: every step. Set by `build_system` from the activity table of the model
    #: (model/activity.py), not by the term: a term does not know about
    #: steps. FEBio counterpart: FEStepComponent::IsActive, which the solver
    #: asks before it takes a load, an interface or a constraint.
    steps: tuple | None = None
    #: What the term does with the undeformed node positions when they are a
    #: parameter (assembly/node_positions.py): "follows" it, or the term says
    #: "not read". None, the default, is refused: the term may read them.
    node_positions: str | None = None

    def node_positions_refusal(self) -> str | None:
        """Why this term, as it is set now, has no gradient with respect to
        the node positions, or None."""
        return None

    def bind_blocks(self, rows: wp.array, cols: wp.array, vals: wp.array) -> None:
        """Receive the term's slice of the system's block buffer. `linearize`
        writes its blocks there."""
        self.rows, self.cols, self.vals = rows, cols, vals

    def update(self, state: State) -> int:
        """Bring the term's own data to `state` (point data for a domain,
        pairing for contact, current facet geometry for a follower load).
        Returns a status code from materials/status.py."""
        return OK

    def begin_time_step(self) -> None:
        """Called once before the first iterate of every time step attempt.
        FEBio counterpart: the PreSolveUpdate of a domain, which moves the
        history of its material points on. Nothing for most terms; the beam
        domain takes its current rotations as those the time step starts from
        (FEBio's m_Rp = m_Rt; elements/beam_domain.py)."""

    def activate(self, state: State) -> None:
        """Called once when an analysis step in which the term starts to act
        begins, with the State the step starts from (the end of the step
        before), before the first time step is prepared. FEBio counterpart:
        FEStepComponent::Activate, called from FEAnalysis::Activate. Nothing
        for most terms; sticky contact projects its surface here."""

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        raise NotImplementedError

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent | None:
        """The term's part of K. FEBio lets some terms give Newton a tangent
        that is not the derivative of their residual (the symmetrized
        pressure stiffness; `tangent_scale` on a material). With exact=True a
        term must return the true derivative, which is what the adjoint
        needs. A term whose tangent is always exact ignores the flag."""
        return None

    def mass_coefficients(self) -> np.ndarray | None:
        """Consistent mass of the term, one number per stiffness block in the
        order of its blocks: the block of a node pair is that number times
        the identity (FEBio: MassMatrix of the domain). None for a term
        without mass (a load, springs: FEDiscreteElasticDomain adds none)."""
        return None

    def write_mass(self, mass: wp.array, offset: int) -> bool:
        """Write `mass_coefficients` into mass[offset : offset + block_count]
        with a kernel that reads the term's parameter arrays, and return
        True; or return False, for a term whose mass is fixed when the system
        is built. A term that returns True has a mass that follows its
        parameters, in a run and on a tape (the truss domain: its area; the
        invariant beam: its section)."""
        return False

    def add_lumped_mass(self, out: wp.array) -> bool:
        """Add the row sums of the consistent mass to `out`, one number per
        entry of the field table, with a kernel that reads the term's
        parameter arrays, and return True; or return False, as `write_mass`
        does. For what acts through the mass of a part besides inertia and
        mass damping: a body force (loads/body_force.py)."""
        return False

    def augment(self, state: State, naug: int) -> bool:
        """The augmentation of a term enforced by augmented Lagrangian.

        Called by the Newton loop when the iteration of a time step has
        converged (solvers/nonlinear/newton.py), on every term that acts in
        the analysis step and defines this method, with

            state   the converged iterate; the term's own data is that of
                    its last `update` at this iterate
            naug    the number of augmentations made before this one in
                    the time step (FEBio's m_naug), from 0

        Returns True if the term's multipliers have converged. If not, the
        term replaces them here and returns False: the loop then computes
        the residual anew at the same iterate and goes on iterating, and
        calls again when that has converged. A term keeps the multipliers
        of the last converged time step itself and returns to them in
        `begin_time_step` and `rollback`, as it does with any history
        (`commit`, `restart_data`).

        The default, True, is a term with nothing to augment; the loop does
        not call it. A term in penalty form that defines the method answers
        True, as FEBio's Augment does with `laugon` off.

        FEBio counterpart: the Augment of a contact interface, a nonlinear
        constraint or a domain. FESolver::Augment calls it on every active
        one, also after one has answered false, and so does the loop."""
        return True

    def nodal_force(self, state: State, history: Any = None) -> np.ndarray:
        """The force the term applies at the nodes at `state`: (n, 3) host
        array by entry of the field table, in the residual's sign (external
        - internal), so for an enforcement term the force it applies to the
        body it enforces on.

        The default is the term's residual into zeros after `update` at
        `state`, with `history` passed to `residual` (None for a term that
        keeps none). It changes the term's own data as an update at `state`
        does, and nothing else. A term whose last residual differs from what
        an evaluation now would give overrides it: an augmented term after
        its last augmentation, whose equilibrium is with the multipliers
        from before it (contact/sliding_elastic.py).

        Summed over the nodes of a contact surface this is FEBio's plot
        variable `contact force` of the surface (m_Ft of
        FESlidingElasticInterface::LoadVector). FEBio has no nodal variable
        of it."""
        out = wp.zeros(len(state.u), dtype=wp.vec3d, device=state.u.device)
        self.update(state)
        self.residual(state, history, out)
        return out.numpy().astype(np.float64)

    def commit(self, trial_history: Any) -> None:
        """Accept trial history on a converged step. Nothing for most
        terms; a solid domain whose material has history makes the trial
        array the committed one (elements/brick_domain.py)."""

    def rollback(self) -> None:
        """Discard trial history on a rejected step. Nothing for most
        terms, and nothing for a material with history either: its committed
        array is not touched until `commit`."""

    def restart_data(self) -> dict | None:
        """What the term keeps from one converged state to the next, as host
        arrays by key, or None for a term that keeps nothing (most: point
        data and contact pairing are computed from the State). Called by
        `run` after a converged time step, for the restart record of the
        State. FEBio counterpart: the term's Serialize, of which only the
        history is needed here."""
        return None

    def has_history(self) -> bool:
        """Whether the term keeps something from one converged state to the
        next, so that a State it acts at must carry it (io/state_file.py,
        `read_state`). By default, whether `restart_data` gives anything; a
        term whose history begins only when it is activated says so itself."""
        return self.restart_data() is not None

    def history_shapes(self) -> dict | None:
        """The keys and shapes of the arrays `restart_data` gives, which a
        State read onto the term must hold (io/state_file.py, `read_state`):
        {key: shape}, or None for a term that keeps nothing. By default those
        of `restart_data` now; a term whose history begins only when it is
        activated gives them before that itself."""
        data = self.restart_data()
        return None if data is None else {key: tuple(np.shape(v)) for key, v in data.items()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        """Put back what `restart_data` gave, for a run that continues from
        the converged `state`. None for a term that did not act at `state`:
        a term with history then returns to how it was built, since the
        system may have run past `state` before."""

    def parameters(self) -> dict:
        """Device arrays that hold differentiable parameters, by name."""
        return {}

    def parameter_entries(self, key: str) -> np.ndarray | None:
        """Which entries of the field table a parameter acts on, for an
        array of `parameters()` with one row per element.

        Returns an integer array (rows of the parameter array, m): row e
        lists every entry whose residual changes when row e of the array
        `key` changes, at fixed displacements, through this term or any
        other that reads the array (the mass, a body force). For a truss,
        its two nodes. None, the default, for an array that is not per
        element (material parameters shared by a part) or whose reach the
        term does not state.

        The forward sensitivities use it to difference the residual for
        several directions in one evaluation (sensitivity/forward.py,
        `share`): two parameters that act on no entry in common can be moved
        together. So the list must be complete; an entry too many only
        costs sharing.
        """
        return None


# ---------------------------------------------------------------------------
# constraints: kept in the system and masked


@wp.kernel
def _mask_vector(x: wp.array(dtype=vec3d), free: wp.array(dtype=vec3d)):
    i = wp.tid()
    x[i] = wp.cw_mul(x[i], free[i])


@wp.kernel
def _add_vectors(x: wp.array(dtype=vec3d), y: wp.array(dtype=vec3d)):
    i = wp.tid()
    y[i] = y[i] + x[i]


@wp.kernel
def _constrain_blocks(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
    free: wp.array(dtype=vec3d),
    count: int,
    out_vals: wp.array(dtype=mat33d),
):
    """Values of the constrained system: each term block with its constrained
    rows and columns zeroed, followed by one diagonal block per entry with a
    unit entry for each constrained component. Constrained unknowns solve to
    zero and a symmetric matrix stays symmetric."""
    k = wp.tid()
    if k < count:
        out_vals[k] = wp.diag(free[rows[k]]) * vals[k] * wp.diag(free[cols[k]])
    else:
        out_vals[k] = wp.diag(vec3d(1.0, 1.0, 1.0) - free[k - count])


@wp.kernel
def _apply_scalar_blocks(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    x: wp.array(dtype=vec3d),
    alpha: wp.float64,
    y: wp.array(dtype=vec3d),
):
    """y += alpha M x for blocks that are a number times the identity (mass,
    mass damping). Reads x and adds to y only, so a tape passes through it."""
    k = wp.tid()
    c = coefficient[k]
    if c != wp.float64(0.0):
        wp.atomic_add(y, rows[k], (alpha * c) * x[cols[k]])


@wp.kernel
def _add_scalar_blocks(
    mass: wp.array(dtype=wp.float64),
    mass_scale: wp.float64,
    vals: wp.array(dtype=mat33d),
):
    """vals += mass_scale mass I, block by block."""
    k = wp.tid()
    c = mass_scale * mass[k]
    if c != wp.float64(0.0):
        vals[k] = vals[k] + wp.diag(vec3d(c, c, c))


@wp.kernel
def _apply_damping(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    C: wp.array(dtype=wp.float64),  # (1,) the parameter
    factor: wp.float64,  # load curve value of C
    v: wp.array(dtype=vec3d),
    y: wp.array(dtype=vec3d),
):
    """y -= (C factor) M v over the blocks of one mass damping load. Reads C
    and v and adds to y only, so a tape passes through it to both."""
    k = wp.tid()
    c = coefficient[k]
    if c != wp.float64(0.0):
        wp.atomic_sub(y, rows[k], (C[0] * factor * c) * v[cols[k]])


@wp.kernel
def _apply_damping_where(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    live: wp.array(dtype=wp.float64),  # 1 on the blocks of domains that update their velocity in a static step
    want: wp.float64,  # 1: those blocks; 0: the others
    C: wp.array(dtype=wp.float64),
    factor: wp.float64,
    v: wp.array(dtype=vec3d),
    y: wp.array(dtype=vec3d),
):
    """y -= (C factor) M v over the blocks of one mass damping load whose
    domain is of the kind `want` (`System._static_damping_residual`)."""
    k = wp.tid()
    c = coefficient[k]
    if c != wp.float64(0.0) and live[k] == want:
        wp.atomic_sub(y, rows[k], (C[0] * factor * c) * v[cols[k]])


@wp.kernel
def _add_damping_blocks(
    coefficient: wp.array(dtype=wp.float64),
    C: wp.array(dtype=wp.float64),
    scale: wp.float64,
    vals: wp.array(dtype=mat33d),
):
    """vals += (C scale coefficient) I, block by block."""
    k = wp.tid()
    c = C[0] * scale * coefficient[k]
    if c != wp.float64(0.0):
        vals[k] = vals[k] + wp.diag(vec3d(c, c, c))


@wp.kernel
def _add_damping_blocks_scaled(
    coefficient: wp.array(dtype=wp.float64),
    scaled: wp.array(dtype=wp.float64),
    C: wp.array(dtype=wp.float64),
    scale: wp.float64,
    alpha_f: wp.float64,
    vals: wp.array(dtype=mat33d),
):
    """vals += (C scale coefficient) I, times alpha_f on the blocks of the
    domains whose body force stiffness FEBio scales with it (`scaled` 1)."""
    k = wp.tid()
    c = C[0] * scale * coefficient[k]
    if scaled[k] != wp.float64(0.0):
        c = c * alpha_f
    if c != wp.float64(0.0):
        vals[k] = vals[k] + wp.diag(vec3d(c, c, c))


@wp.kernel
def _scale_blocks(vals: wp.array(dtype=mat33d), scale: wp.float64):
    k = wp.tid()
    vals[k] = scale * vals[k]


def scale_blocks(vals: wp.array, scale: float) -> None:
    """vals *= scale, for a term whose stiffness FEBio scales with alpha_f
    and whose own kernel has no such factor. Nothing is launched at 1."""
    if scale != 1.0 and vals.shape[0]:
        wp.launch(_scale_blocks, dim=vals.shape[0], inputs=[vals, scale], device=vals.device)


@wp.kernel
def _masked_mass(mass: wp.array(dtype=wp.float64), on: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    """out = on * mass: the mass on the blocks one mass damping load acts on."""
    k = wp.tid()
    out[k] = on[k] * mass[k]


@wp.kernel
def _scalar_to_blocks(coefficient: wp.array(dtype=wp.float64), vals: wp.array(dtype=mat33d)):
    k = wp.tid()
    c = coefficient[k]
    vals[k] = wp.diag(vec3d(c, c, c))


@wp.kernel
def _apply_blocks(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
    x: wp.array(dtype=vec3d),
    alpha: wp.float64,
    y: wp.array(dtype=vec3d),
):
    """y += alpha K x, straight from the blocks."""
    k = wp.tid()
    wp.atomic_add(y, rows[k], alpha * (vals[k] * x[cols[k]]))


# ---------------------------------------------------------------------------


class System:
    """A compiled model as the solver sees it: a field table and a term list.

    FEBio counterpart: FEModel after Init, as FESolidSolver2 uses it. Built by
    analysis/steps.py; holds nothing about valves, patches or devices.
    """

    def __init__(self, model, fields: FieldTable, terms: list, device):
        self.model = model
        self.fields = fields
        # Every term of every analysis step, in the order of the block
        # buffer, and those that act in the current step (`set_step`). The
        # passes of an iteration go over `terms`; with one step the two are
        # the same list.
        self.all_terms = terms
        self.terms = terms
        self.step = 0
        self.device = device
        self.n = n = fields.count
        self.free = wp.array(fields.free, dtype=vec3d, device=device)
        # Parameters of the prescribed conditions (the `scale` of a `normal
        # displacement`): from here on device arrays of one number each, as
        # the parameters of the terms are, so that a gradient has a place.
        # They act through the targets of the prescribed components and not
        # through the residual (FieldTable.prescribed_parameter_gradients).
        for name in list(fields.parameters):
            fields.parameters[name] = wp.array(
                [fields.parameter_value(name)], dtype=wp.float64, device=device, requires_grad=True
            )
        # 1 at the entries of the variable `rotation` (beam nodes), or None
        # for a model without any.
        mask = fields.rotation_mask()
        # A beam whose nodal rotation is a rotation vector that an iterate
        # adds to (elements/invariant_beam_domain.py) is not under FEBio's
        # rule: its entries are updated as displacements are.
        febio_rule = np.zeros_like(mask)
        added = np.zeros_like(mask)
        for term in terms:
            # A beam part says which rule its rotation entries follow
            # (`additive_rotations`: True for the invariant beam, False for
            # FEBio's); other terms have no rotation entries of their own.
            rule = getattr(term, "additive_rotations", None)
            if rule is not None:
                (added if rule else febio_rule)[np.asarray(term.rotation_entries).reshape(-1)] = 1
        if (febio_rule & added).any():
            raise NotImplementedError(
                "a node is shared by a linear-beam part and an invariant-beam part: their rotations follow "
                "different rules of update"
            )
        mask[added == 1] = 0
        self.is_rotation = wp.array(mask, dtype=wp.int32, device=device) if mask.any() else None

        # One block buffer for the whole system: a slice per term, then one
        # diagonal block per entry for the constraints.
        self.block_count = total = sum(t.block_count for t in terms)
        rows = np.zeros(total + n, dtype=np.int32)
        rows[total:] = np.arange(n)
        self.rows = wp.array(rows, dtype=wp.int32, device=device)
        self.cols = wp.array(rows, dtype=wp.int32, device=device)
        self.vals = wp.zeros(total + n, dtype=mat33d, device=device)
        self.constrained_vals = wp.zeros(total + n, dtype=mat33d, device=device)
        offset = 0
        for term in terms:
            end = offset + term.block_count
            term.bind_blocks(self.rows[offset:end], self.cols[offset:end], self.vals[offset:end])
            offset = end
        self._A = warp.sparse.bsr_zeros(n, n, mat33d, device=device)
        self._map = None  # triplet-to-block map, built at the first assembly
        self._blocks_placed = False  # the terms have written their (row, column) pairs
        # Dynamics (analysis/dynamics.py): None for a static model.
        self.time_integration = None
        #: The stiffness Newton uses for mass damping (decision D4):
        #:   "febio-4.13"  C / dt per unit mass, with the sign per domain of
        #:                 FEBio through 4.13.0 (added for solids and trusses,
        #:                 subtracted for shells)
        #:   "consistent"  C / dt per unit mass, added for every domain
        #:   "febio"       FEBio's stiffness since its commit 95263fa (develop,
        #:                 after 4.13.0): C gamma / (beta dt), times alpha_f
        #:                 on solid and shell domains and not on trusses
        #:                 (FELinearTrussDomain::BodyForceStiffness has none)
        #:   "exact"       the derivative of the damping force, C gamma / (beta dt)
        #:                 times alpha_f on every domain
        #: The adjoint always uses the derivative (exact=True).
        self.damping_tangent = DAMPING_TANGENT
        self.mass = None  # (total,) consistent mass per block
        self.all_damping_loads = []  # one DampingLoad per `mass damping` load
        self.damping_loads = []  # those acting in the current step
        # Per analysis step: its TimeIntegration, or None for a static step.
        # None for a model whose steps are all static.
        self.step_time_integration = None
        # Dependent entries (assembly/reduction.py): None for a system
        # without any. Set by `set_reduction` before the first assembly.
        self.reduction = None
        self._rows_all = self._cols_all = None  # the block list with the carried blocks
        # The undeformed node positions as a parameter (`follow_node_positions`).
        self.node_positions = None

    def follow_node_positions(self) -> NodePositions:
        """Make the undeformed positions of the nodes a parameter,
        `node_position`, of `parameter_gradient` and `parameter_sensitivity`:
        a shape gradient. For a static model of `invariant-beam` parts with
        nodal loads; anything else is refused (assembly/node_positions.py).
        Returns the NodePositions: the array, and the node of each row."""
        if self.node_positions is None:
            self.node_positions = NodePositions(self)
        return self.node_positions

    def history_holders(self) -> list:
        """What can keep something from one converged state to the next: the
        terms, and after them the prestrain constraints (`augmentations`,
        which `build_system` sets), which are not terms but answer the same
        calls (`restart_data`, `set_restart_data`, `has_history`,
        `history_shapes`, `steps`)."""
        return [*self.all_terms, *getattr(self, "augmentations", ())]

    def restart_keys(self) -> dict:
        """The key of each history holder in a restart record, by its id: its
        name, and for the second and later terms of one name (two rigid
        revolute joints, whose name is that of their class) the name with
        " #2", " #3" and so on, in the order of `history_holders`, which a system
        built from the same input repeats. A record keyed by name alone would
        give both joints the last one's multipliers."""
        keys, count = {}, {}
        for term in self.history_holders():
            count[term.name] = count.get(term.name, 0) + 1
            key = term.name if count[term.name] == 1 else f"{term.name} #{count[term.name]}"
            if key in keys.values():
                raise ValueError(f"two terms have the restart key {key!r}: rename one")
            keys[id(term)] = key
        return keys

    def set_reduction(self, reduction) -> None:
        """Give the system its dependent entries: unknowns that follow other
        unknowns (the nodes of a rigid body, the parent of a linear
        constraint), whose residual and blocks are carried to their masters
        after the terms have assembled (assembly/reduction.py). The owner of
        the table marks the dependent components DEPENDENT in the field
        table, keeps the matrices of the table current and writes the values
        of the dependent entries. Before the first assembly only: the
        pattern of the matrix includes the carried blocks."""
        if self._map is not None:
            raise RuntimeError("set_reduction: the matrix pattern is already built")
        self.reduction = reduction

    @property
    def has_damping(self) -> bool:
        return bool(self.damping_loads)

    def set_dynamics(self, time_integration, damping=None) -> None:
        """Make the system dynamic: collect every term's mass, one number per
        block of the buffer, and the mass damping loads.

        The mass couples the node pairs the stiffness blocks couple, so it
        needs no pattern of its own and is computed once (decision D1:
        consistent mass, as FEBio).

        Args:
            time_integration: The TimeIntegration of the step.
            damping: The `mass damping` loads, as loads/mass_damping.py lists
                them (`damping_loads`): each with a name, C, the load curve
                of C or None, and the names of the terms it acts on. The
                force of each is C M v on those terms.
        """
        mass = np.zeros(self.block_count)
        sign = np.zeros(self.block_count)
        scaled = np.zeros(self.block_count)
        live = np.zeros(self.block_count)
        # The blocks of each term with mass, by its restart key: a damping
        # load names parts, and a part's key is its name (part names are
        # unique, and the parts come first in `all_terms`). By name alone, a
        # part named "rigid bodies" met the term of the rigid bodies, which
        # has that name too and comes later, and the load acted on the rigid
        # bodies in place of the part.
        keys = self.restart_keys()
        slices = {}
        offset = 0
        for term in self.all_terms:
            end = offset + term.block_count
            m = term.mass_coefficients()
            if m is not None:
                mass[offset:end] = m
                sign[offset:end] = term.body_force_stiffness_sign
                scaled[offset:end] = 1.0 if term.body_force_stiffness_alpha_f else 0.0
                live[offset:end] = 1.0 if term.static_velocity_update else 0.0
                slices[keys[id(term)]] = slice(offset, end)
            offset = end
        self.time_integration = time_integration
        self.mass = wp.array(mass, dtype=wp.float64, device=self.device, requires_grad=True)
        # 1 on the blocks of the domains whose body force stiffness FEBio
        # scales with alpha_f (Term.body_force_stiffness_alpha_f).
        self._damping_alpha_f = wp.array(scaled, dtype=wp.float64, device=self.device)
        # 1 on the blocks of the domains whose material points follow the
        # nodal velocity in a static step (Term.static_velocity_update).
        self._velocity_live = wp.array(live, dtype=wp.float64, device=self.device)
        # Terms whose mass follows their parameters (Term.write_mass), with
        # the place of their blocks: the mass is brought up to date at every
        # `update`, so it follows a changed parameter and carries a gradient.
        self._mass_writers = []
        offset = 0
        for term in self.all_terms:
            if term.block_count and term.write_mass(self.mass, offset):
                self._mass_writers.append((term, offset))
            offset += term.block_count
        self.all_damping_loads = []
        for name, C, load_controller, term_names, *rest in damping or []:
            coefficient = np.zeros(self.block_count)
            for term_name in term_names:
                if term_name in slices:
                    coefficient[slices[term_name]] = mass[slices[term_name]]
            if not coefficient.any():
                continue  # no part with mass under this load
            self.all_damping_loads.append(
                DampingLoad(
                    steps=rest[0] if rest else None,
                    name=name,
                    C=wp.array([float(C)], dtype=wp.float64, device=self.device, requires_grad=True),
                    coefficient=wp.array(coefficient, dtype=wp.float64, device=self.device, requires_grad=True),
                    # The same with FEBio's sign per domain, for the Newton tangent.
                    newton=wp.array(sign * coefficient, dtype=wp.float64, device=self.device),
                    load_controller=load_controller,
                    on=wp.array((coefficient != 0.0).astype(np.float64), dtype=wp.float64, device=self.device),
                    on_signed=wp.array(sign * (coefficient != 0.0), dtype=wp.float64, device=self.device),
                )
            )
        self.damping_loads = [d for d in self.all_damping_loads if d.steps is None or self.step in d.steps]

    def set_step(self, step: int, first_time_step: bool = False) -> None:
        """Make `step` the current analysis step.

        FEBio counterpart: FEAnalysis::Activate, and the parts of
        FESolidSolver2::Init that depend on the step. FEBio numbers its
        equations again for the step; here the unknowns stay as they are and
        four things change:

            the mask          `free`, from the field table of the step
            the terms         those whose `steps` include the step
            the damping loads likewise
            time integration  that of the step, or None for a static step,
                              so that mass enters only a dynamic step

        The matrix pattern is that of all terms, whatever the step: the
        blocks of a term that does not act hold zeros (`tangent`).

        Args:
            step: Index of the analysis step.
            first_time_step: True while the first time step of the step is
                being solved, in which components a fixed condition of the
                step has just taken are brought to zero (FieldTable.set_step).
        """
        self.step = step
        self.fields.set_step(step, first_time_step)
        self.free.assign(self.fields.free)
        acts = lambda x: x.steps is None or step in x.steps
        self.terms = [t for t in self.all_terms if acts(t)]
        self.damping_loads = [d for d in self.all_damping_loads if acts(d)]
        if self.step_time_integration is not None:
            self.time_integration = self.step_time_integration[step]

    def state(self, requires_grad: bool = False) -> State:
        """A zero state. The call mirrors Newton's `Model.state(requires_grad=...)`."""
        u = wp.zeros(self.n, dtype=vec3d, device=self.device, requires_grad=requires_grad)
        if self.time_integration is None:
            return State(time=0.0, u=u)
        zeros = lambda: wp.zeros(self.n, dtype=vec3d, device=self.device, requires_grad=requires_grad)
        return State(time=0.0, u=u, v=zeros(), a=zeros(), a_mass=zeros())

    # -- the three passes of an iteration -----------------------------------

    def refresh_mass(self) -> None:
        """Bring the mass, and the mass each damping load acts on, up to the
        parameter arrays of the terms whose mass follows them (the area of a
        truss, the section of an invariant beam). FEBio evaluates the mass
        from the material and the geometry whenever it builds a matrix; here
        the other terms' mass is fixed when the system is built
        ([deviations.md], row 23). Called by `update`, so on a tape the mass
        passes its gradient to those parameters."""
        if self.mass is None or not self._mass_writers:
            return
        for term, offset in self._mass_writers:
            term.write_mass(self.mass, offset)
        for load in self.all_damping_loads:
            for on, out in ((load.on, load.coefficient), (load.on_signed, load.newton)):
                wp.launch(_masked_mass, dim=self.block_count, inputs=[self.mass, on], outputs=[out], device=self.device)

    def apply_mass(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha M x with the unconstrained mass. Needs the block
        positions (one `tangent` first)."""
        total = self.block_count
        wp.launch(
            _apply_scalar_blocks,
            dim=total,
            inputs=[self.rows[:total], self.cols[:total], self.mass, x, alpha],
            outputs=[y],
            device=self.device,
        )

    def update(self, state: State) -> None:
        """Every term brings its data to `state`. The material is called here,
        once per integration point, and nowhere else in an iteration."""
        self.refresh_mass()
        for term in self.terms:
            status = term.update(state)
            if status != OK:
                kind = "negative Jacobian" if status == NEGATIVE_JACOBIAN else "non-finite stress"
                raise SolveError(f"{kind} in {term.name!r}")
        for load in self.damping_loads:
            # A load curve on C, at the time being solved, as for every load.
            if load.load_controller is not None:
                load.factor = float(load.load_controller.value(state.time))

    def residual(self, state: State, requires_grad: bool = False) -> wp.array:
        """R = F_external - F_internal at the last `update`."""
        R = wp.zeros(self.n, dtype=vec3d, device=self.device, requires_grad=requires_grad)
        for term in self.terms:
            term.residual(state, None, R)
        if self.time_integration is not None and state.a_mass is not None:
            self._dynamic_residual(state, R)
        elif self.time_integration is None and state.v_material is not None and self.damping_loads:
            self._static_damping_residual(state, R)
        if self.reduction is not None:
            # What the terms assembled on a dependent entry goes to its
            # masters (FEResidualVector::Assemble for a rigid node).
            self.reduction.carry_residual(R)
        return R

    def _static_damping_residual(self, state: State, R: wp.array) -> None:
        """R -= C M v for the `mass damping` loads of a static step that
        follows a dynamic one.

        FEBio adds every active body load to the residual of a static step
        (FESolidSolver2::Residual), and FEMassDamping::force reads the
        velocity of the material point. In a static step that velocity is
        not zero if a dynamic step went before: the solid and shell domains
        do not update it there, so it is that of the last dynamic time
        step (State.v_material), a constant force for the whole step; the
        three-field solid and the truss domain update it from the nodal
        velocity (State.v), which FEBio's predictor changes in every time
        step. Followed as FEBio has it (seen in a FEBio 4.13.0 run of
        sh_two_step_dynamic_static: docs/design/steps.md, decision ST6)."""
        if not self._blocks_placed:
            self.tangent(state)
        total = self.block_count
        rows, cols = self.rows[:total], self.cols[:total]
        for load in self.damping_loads:
            for want, v in ((0.0, state.v_material), (1.0, state.v)):
                wp.launch(
                    _apply_damping_where,
                    dim=total,
                    inputs=[rows, cols, load.coefficient, self._velocity_live, want, load.C, load.factor, v],
                    outputs=[R],
                    device=self.device,
                )

    def _dynamic_residual(self, state: State, R: wp.array) -> None:
        """R -= M (alpha_m a + (1 - alpha_m) a_n) + C M v: FEBio's inertial
        forces (InertialForces of the elastic domains) and the `mass damping`
        body force, both through the mass blocks."""
        if not self._blocks_placed:
            # The mass goes through the block positions, which the terms
            # write when they first linearize. A run does that before any
            # residual; a caller that starts with a residual gets it here.
            self.tangent(state)
        total = self.block_count
        args = dict(dim=total, outputs=[R], device=self.device)
        rows, cols = self.rows[:total], self.cols[:total]
        wp.launch(_apply_scalar_blocks, inputs=[rows, cols, self.mass, state.a_mass, -1.0], **args)
        for load in self.damping_loads:
            # C v at the material point, with FEBio's v there: the velocity
            # at alpha_f (State.domain_v), which is `v` when alpha_f = 1.
            wp.launch(
                _apply_damping, inputs=[rows, cols, load.coefficient, load.C, load.factor, state.domain_v], **args
            )

    def tangent(self, state: State, exact: bool = False) -> None:
        """Every term writes its blocks of K at the last `update` into the
        system's buffer. With exact=True, K = -dR/du exactly (see
        Term.linearize)."""
        for term in self.terms:
            if term.linearize(state, None, exact) is None and term.block_count:
                term.vals.zero_()
        if len(self.terms) != len(self.all_terms):
            # Terms that do not act in the current step: their blocks stay in
            # the pattern and hold zeros. The first time, each writes its
            # (row, column) pairs, so that the pattern map of the system is
            # that of all terms from the first assembly on. `update` and
            # `linearize` are called on such a term for that purpose only:
            # its values are set to zero right after, and its residual is
            # never called, so nothing of it reaches the tangent, the
            # residual or the reaction forces.
            acting = {id(t) for t in self.terms}
            for term in self.all_terms:
                if id(term) in acting or not term.block_count:
                    continue
                if not self._blocks_placed:
                    term.update(state)
                    term.linearize(state, None, exact)
                term.vals.zero_()
        self._blocks_placed = True
        if self.time_integration is not None and state.dt > 0.0:
            # FESolidSolver2::StiffnessMatrix: the mass scaled by
            # alpha_m / (beta dt^2). Mass damping: through FEBio 4.13.0 the
            # stiffness is C / dt per unit mass (FEMassDamping::stiffness),
            # which is not the derivative of its force, C gamma / (beta dt),
            # and the shell domain adds it with the opposite sign. FEBio's
            # commit 95263fa (develop) made it the
            # derivative, with one sign, except on trusses at alpha_f below 1.
            # "febio", the default, follows that commit; "exact" is the
            # derivative; "consistent" is C / dt with one sign;
            # "febio-4.13" follows 4.13.0 in both; exact=True
            # gives the derivative whatever the choice (decision D4).
            ti = self.time_integration
            mass_scale = ti.alpha_m / (ti.beta * state.dt**2)
            choice = "exact" if exact else self.damping_tangent
            damping_scale = ti.gamma / (ti.beta * state.dt) if choice in ("exact", "febio") else 1.0 / state.dt
            wp.launch(
                _add_scalar_blocks,
                dim=self.block_count,
                inputs=[self.mass, mass_scale],
                outputs=[self.vals],
                device=self.device,
            )
            alpha_f = state.alpha_f
            for load in self.damping_loads:
                # C at this time is the value of the input times its load
                # curve (FEMassDamping::stiffness reads the current m_C).
                if alpha_f == 1.0:
                    wp.launch(
                        _add_damping_blocks,
                        dim=self.block_count,
                        inputs=[
                            load.newton if choice == "febio-4.13" else load.coefficient,
                            load.C,
                            load.factor * damping_scale,
                        ],
                        outputs=[self.vals],
                        device=self.device,
                    )
                elif choice in ("febio-4.13", "febio"):
                    # FEBio's solid and shell domains scale the stiffness of
                    # a body force with alpha_f; its truss domain does not
                    # (FELinearTrussDomain::BodyForceStiffness), in 4.13.0
                    # and in develop.
                    wp.launch(
                        _add_damping_blocks_scaled,
                        dim=self.block_count,
                        inputs=[
                            load.newton if choice == "febio-4.13" else load.coefficient,
                            self._damping_alpha_f,
                            load.C,
                            load.factor * damping_scale,
                            alpha_f,
                        ],
                        outputs=[self.vals],
                        device=self.device,
                    )
                else:
                    # The force reads alpha_f v + (1 - alpha_f) v_n, so its
                    # derivative has the factor alpha_f on every domain.
                    wp.launch(
                        _add_damping_blocks,
                        dim=self.block_count,
                        inputs=[load.coefficient, load.C, load.factor * damping_scale * alpha_f],
                        outputs=[self.vals],
                        device=self.device,
                    )
        elif (
            not exact
            and self.damping_tangent in ("febio-4.13", "febio")
            and self.mass is not None
            and self.damping_loads
            and state.dt > 0.0
        ):
            # A static step of a model that also has a dynamic one. The mass
            # damping force is zero here (FEBio's velocity stays zero in a
            # static step), but FEBio's solver asks every active body load
            # for its stiffness whatever the analysis type
            # (FESolidSolver2::StiffnessMatrix), and FEMassDamping::stiffness
            # gives C / dt per unit mass. So the Newton tangent of a static
            # step of FEBio 4.13.0 has it, with its sign per domain, and its
            # iteration counts follow: on sh_two_step_pressure 48 iterations
            # in the static step with it and 33 without, in FEBio 4.13.0 as
            # here. The converged state is the same. FEBio at e71ed38 still adds a
            # stiffness there, now C gamma / (beta dt), and takes 54
            # iterations in that static step; `"febio"` follows it (below).
            # "exact" and "consistent" add nothing: the derivative of a zero
            # force is zero.
            # "febio" follows develop: C gamma / (beta dt) with one sign, the
            # gamma and beta of the static step's own solver (FETimeInfo is
            # set from them in every analysis type), and alpha_f 1.
            if self.damping_tangent == "febio":
                solver = self.model.steps[self.step].control.child("solver")
                beta = float(solver.get("beta", 0.25)) if solver is not None else 0.25
                gamma = float(solver.get("gamma", 0.5)) if solver is not None else 0.5
                coefficient, scale = "coefficient", gamma / (beta * state.dt)
            else:
                coefficient, scale = "newton", 1.0 / state.dt
            for load in self.damping_loads:
                wp.launch(
                    _add_damping_blocks,
                    dim=self.block_count,
                    inputs=[getattr(load, coefficient), load.C, load.factor * scale],
                    outputs=[self.vals],
                    device=self.device,
                )

    # -- matrices ------------------------------------------------------------

    def constrained_matrix(self, with_contact: bool = True):
        """The matrix the linear solve uses, from the last `tangent`. The
        sparsity is analysed at the first call; later calls refill values."""
        total = self.block_count
        rows, cols = self.rows, self.cols
        if self.reduction is not None:
            # The carried blocks follow the blocks of the terms and the
            # diagonal in one longer list, with (row, column) pairs that are
            # fixed once the terms have placed theirs.
            if self._rows_all is None:
                self.reduction.lay_out(self.rows.numpy()[:total], self.cols.numpy()[:total])
                extra = self.reduction.carried
                host = lambda own, carried: np.concatenate([own.numpy(), carried.numpy()]) if extra else own.numpy()
                self._rows_all = wp.array(host(self.rows, self.reduction.rows), dtype=wp.int32, device=self.device)
                self._cols_all = wp.array(host(self.cols, self.reduction.cols), dtype=wp.int32, device=self.device)
                self.constrained_vals = wp.zeros(total + self.n + extra, dtype=mat33d, device=self.device)
            rows, cols = self._rows_all, self._cols_all
            if self.reduction.carried:
                self.reduction.carry_blocks(self.vals, self.free, self.constrained_vals[total + self.n :])
        wp.launch(
            _constrain_blocks,
            dim=total + self.n,
            inputs=[self.rows, self.cols, self.vals, self.free, total],
            outputs=[self.constrained_vals],
            device=self.device,
        )
        if self._map is None:
            self._map = warp.sparse.bsr_set_from_triplets(
                self._A,
                rows,
                cols,
                self.constrained_vals,
                prune_numerical_zeros=False,
                build_mapping=True,
            )
            self._A.nnz_sync()
        else:
            warp.sparse.bsr_set_from_mapped_values(self._A, self._map, self.constrained_vals)
        # Terms whose pattern follows the solution (contact) keep their
        # blocks in a matrix of their own. The structural matrix and its map
        # stay as they are; the sum is a new matrix.
        mask = self.free
        if self.reduction is not None:
            # A term that masks a matrix of its own keeps the blocks on the
            # dependent entries, which are then carried to their masters.
            mask = wp.array(self.reduction.keep_mask(self.fields.free), dtype=vec3d, device=self.device)
        extra = [K for K in (t.contact_matrix(mask) for t in self.terms if hasattr(t, "contact_matrix")) if K]
        if self.reduction is not None:
            extra = [self.reduction.transform(K, self.free) for K in extra]
        if not extra or not with_contact:
            return self._A
        total = warp.sparse.bsr_copy(self._A)
        for K in extra:
            warp.sparse.bsr_axpy(K, total)
        total.nnz_sync()
        # The zero blocks a contact term leaves to the solver (contact/pattern.py, "near").
        return carry_zero_blocks(extra, total)

    def mass_matrix(self):
        """The constrained mass matrix, for the initial accelerations. It
        goes through the block buffer, so a `tangent` must follow before the
        buffer is used as a stiffness again; every Newton iteration starts
        with one."""
        if not self._blocks_placed:
            raise RuntimeError("mass_matrix needs the block positions: call update and tangent once first")
        wp.launch(
            _scalar_to_blocks,
            dim=self.block_count,
            inputs=[self.mass],
            outputs=[self.vals],
            device=self.device,
        )
        # A term whose mass is not a number per block adds it itself (the
        # rotational inertia of a beam, elements/beam_domain.py).
        for term in self.terms:
            if hasattr(term, "add_initial_mass_blocks"):
                term.add_initial_mass_blocks()
        # The mass alone, as FESolidSolver2::InitAccelerations builds it: no
        # contact stiffness, even if pairs are active at time zero.
        return self.constrained_matrix(with_contact=False)

    def apply_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0, lift: wp.array | None = None) -> None:
        """y += alpha K x with the unconstrained K of the last `tangent`: the
        block buffer, and the terms that offer `apply_own_tangent`. `lift`:
        with dependent entries, an increment of their own added after the
        spread (Reduction.spread)."""
        total = self.block_count
        target = y
        if self.reduction is not None:
            # With dependent entries the product is that of the reduced
            # matrix: the vector is spread to the dependent entries, K is
            # applied, and the result is carried back to the masters.
            x = wp.clone(x)
            self.reduction.spread(x, lift)
            target = wp.zeros_like(y)
        wp.launch(
            _apply_blocks,
            dim=total,
            inputs=[self.rows, self.cols, self.vals, x, alpha],
            outputs=[target],
            device=self.device,
        )
        # A term whose blocks are in a matrix of its own may add its product
        # itself (sticky contact: an attached node that the input moves).
        for term in self.terms:
            if hasattr(term, "apply_own_tangent"):
                term.apply_own_tangent(x, target, alpha)
        if self.reduction is not None:
            self.reduction.carry_residual(target)
            wp.launch(_add_vectors, dim=self.n, inputs=[target], outputs=[y], device=self.device)

    def matrix(self):
        """The unconstrained K of the last `tangent` as a matrix of its own.
        For checks; the solve does not need it."""
        total = self.block_count
        return warp.sparse.bsr_from_triplets(
            self.n,
            self.n,
            self.rows[:total],
            self.cols[:total],
            self.vals[:total],
            prune_numerical_zeros=False,
        )

    def mask(self, x: wp.array) -> None:
        wp.launch(_mask_vector, dim=self.n, inputs=[x, self.free], device=self.device)

    def parameters(self) -> dict:
        """All differentiable parameter arrays, keyed "term key.parameter set".

        The term key is that of `restart_keys`: the term's name, and for the
        second and later terms of one name the name with " #2", " #3" and so
        on (three contact interfaces named "ContactPotential4" in an input of
        FEBio Studio give "ContactPotential4.kc", "ContactPotential4 #2.kc",
        ...). A term that holds several named groups gives full names itself
        (the springs of a model: "discrete set name.material"); see
        `qualified_parameters` on the term."""
        out = {}
        keys = self.restart_keys()
        for term in self.all_terms:
            qualified = getattr(term, "qualified_parameters", False)
            for key, array in term.parameters().items():
                name = key if qualified else f"{keys[id(term)]}.{key}"
                if name in out:
                    raise ValueError(
                        f"two parameter arrays are named {name!r}; part and discrete set names must differ"
                    )
                out[name] = array
        # The C of each mass damping load, which the system applies itself.
        for load in self.all_damping_loads:
            name = f"{load.name}.C"
            if name in out:
                raise ValueError(f"two parameter arrays are named {name!r}; give the mass damping loads names")
            out[name] = load.C
        if self.node_positions is not None:
            if KEY in out:
                raise ValueError(f"two parameter arrays are named {KEY!r}")
            out[KEY] = self.node_positions.array
        # The parameters of the prescribed conditions, held by the field table.
        for name, array in self.fields.parameters.items():
            if name in out:
                raise ValueError(f"two parameter arrays are named {name!r}; give the boundary conditions names")
            out[name] = array
        return out
