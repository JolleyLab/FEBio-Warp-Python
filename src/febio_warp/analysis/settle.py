# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A settled state: how far the end of a dynamic run is from equilibrium.

Design note: docs/design/stop_at_rest.md. A row of docs/design/beyond_febio.md.

FEBio counterpart
    None. A step of FEBio ends at its end time (FEAnalysis::Solve, m_tend)
    and nothing ends it at rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..assembly.system import SolveError, State, System
from ..solvers.linear.warp_linear import solve
from .restart import _restore_terms
from .steps import check_linear_solver, chosen_linear_solver

#: The share of the largest nodal displacement within which a State counts as
#: settled (decision SR1).
SETTLE_TOL = 1e-4
#: The search checks at this share of the duration of the last step. The
#: movement of a State is taken over the same share of the step it ends. A
#: model that swings through its equilibrium moves there by
#: sin(2 pi interval / period) of its amplitude, or more: 0.3 of it at a
#: period as long as the step, all of it from a period of a fifth of the step
#: down. A slower swing is seen less well.
INTERVAL = 0.05


# ---------------------------------------------------------------------------
# the check


@dataclass
class SettledCheck:
    """What `settled` found at a State.

    time          its time
    distance      the largest nodal move of one Newton step on the static
                  equations: the distance to the equilibrium to first order.
                  Infinite where the static stiffness is singular
    displacement  the largest nodal displacement there
    node          the id of the node that moves most, or None
    singular      whether the static stiffness could not be solved with
    movement      the largest distance of any node, over the States of the
                  interval that ends here, from where it is now; None where
                  the check was given one State, and at a State of a static step
    """

    time: float
    distance: float
    displacement: float
    node: int | None = None
    singular: bool = False
    movement: float | None = None

    @property
    def relative(self) -> float:
        """The distance over the largest nodal displacement."""
        return self.distance / self.displacement if self.displacement > 0.0 else math.inf

    def within(self, tol: float = SETTLE_TOL, length: float | None = None) -> bool:
        """Whether the State is settled: its distance, and its movement where
        that is known, within `length` if given, else within `tol` of the
        largest displacement (decision SR1). Without the movement a swing
        through the equilibrium counts as settled."""
        limit = length if length is not None else tol * self.displacement
        return self.distance <= limit and (self.movement is None or self.movement <= limit)

    def __str__(self) -> str:
        if self.singular:
            return (
                f"time {self.time:.6g}: the static stiffness is singular, so the distance from equilibrium is unknown"
            )
        moved = (
            "whether it moves was not looked at"
            if self.movement is None
            else f"moved {self.movement:.3g} in the interval before"
        )
        return (
            f"time {self.time:.6g}: about {self.distance:.3g} from static equilibrium at node {self.node}, "
            f"{self.relative:.2g} of the largest displacement {self.displacement:.4g}; {moved}"
        )


def _movement(nodes: np.ndarray, state: State, states: list) -> float:
    """The largest distance of a node, over `states`, from where it is at `state`."""
    u = state.u.numpy()[nodes]
    return max((float(np.linalg.norm(s.u.numpy()[nodes] - u, axis=1).max()) for s in states), default=0.0)


def settled(system: System, state: State, linear_solver: str = "auto", states: list | None = None) -> SettledCheck:
    """How far a State of a dynamic step is from static equilibrium under
    the loads of its time: the largest nodal move of one Newton step with the
    exact static tangent and the static residual (no mass, no damping).

    An estimate to first order, exact for a linear model and an overestimate
    or an underestimate far from the equilibrium. It costs one factorization.
    With a material with history or anchors (sticky contact) it is the
    distance to the equilibrium with that history held. The State, and the
    system at it, are left as they were.

    One State cannot show a swing: a model that passes through its
    equilibrium at speed is near it. Give `states`, those of the run that led
    here (`keep_states=True`), and the movement over the last INTERVAL of the
    analysis step is reported beside the distance.
    """
    time_steps = int(system.model.steps[state.step].control.get("time_steps", 10))
    return _settled(system, state, linear_solver, states, time_steps)


def _settled(system: System, state: State, linear_solver: str, states, time_steps: int) -> SettledCheck:
    """`settled`, with the movement as for a step of `time_steps`: the search
    asks what a run of the input it would write is going to report."""
    check_linear_solver(system, linear_solver)
    linear_solver = chosen_linear_solver(system, linear_solver)
    if system.reduction is not None:
        raise NotImplementedError(
            "settled: a system with dependent entries (a rigid body with unknowns, a linear constraint) is not built: "
            "the move of the dependent entries is not computed"
        )
    system.set_step(state.step)
    _restore_terms(system, state)
    nodes = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
    has = np.flatnonzero(nodes >= 0)
    nodes = nodes[has]
    largest = lambda x: np.linalg.norm(x[nodes], axis=1)
    movement = None
    if states is not None and system.time_integration is not None:
        size = float(system.model.steps[state.step].control.get("step_size", 0.1))
        since = state.time - (_interval(time_steps) + 1e-6) * size
        movement = _movement(
            nodes, state, [s for s in states if s.step == state.step and since <= s.time <= state.time]
        )
    displacement = float(largest(state.u.numpy()).max())
    # Without time integration the system is that of a static step, as in
    # `equilibrate`; without v_material the damping load has no velocity.
    at = State(state.time, state.u, step=state.step)
    time_integration = system.time_integration
    try:
        system.time_integration = None
        system.update(at)
        R = system.residual(at)
        system.mask(R)
        system.tangent(at, exact=True)
        du, _ = solve(system.constrained_matrix(), R, linear_solver)
        system.mask(du)
        moves = largest(du.numpy())
        if not np.isfinite(moves).all():
            raise SolveError("the static solve is not finite")
    except SolveError:
        return SettledCheck(state.time, math.inf, displacement, singular=True, movement=movement)
    finally:
        system.time_integration = time_integration
        _restore_terms(system, state)
        system.update(state)
        _restore_terms(system, state)
    k = int(moves.argmax())
    node = int(system.model.mesh.node_ids[has[k]])
    return SettledCheck(state.time, float(moves[k]), displacement, node, movement=movement)


def _interval(time_steps: int) -> int:
    """The interval of the search, in time steps of `step_size`."""
    return max(1, math.ceil(INTERVAL * time_steps))
