# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The line `run` of the command line ends with where the last step is
dynamic: how far the end is from static equilibrium (settle.py, `settled`).

Design note: docs/design/stop_at_rest.md, decision SR8. FEBio counterpart:
none (docs/design/beyond_febio.md, A37).

It is made when the run is over and its files are written, and changes none of
them. A check that cannot be made is a line too, never an error.
"""

from __future__ import annotations

from ..assembly.system import RestartRecord, State
from .settle import MAX_JUMP, SETTLE_TOL, SettledCheck, _interval, settled

#: How to get an input that ends settled; there is no command for it.
ASK = 'For an input that ends settled: febio_warp.analysis.settle.write("in.feb", "out.feb")'


def ends_dynamic(model) -> bool:
    return bool(model.steps) and str(model.steps[-1].control.get("analysis", "STATIC")).upper() == "DYNAMIC"


class EndOfRun:
    """An `on_state` of `run` that keeps what the check of the end needs: the
    last State, and for the movement the displacements of the last INTERVAL of
    the last step, on the host. The State before that interval is one
    reference, replaced at each time step. `then` is called first with each
    State.
    """

    def __init__(self, system, then=None):
        self.system, self.then = system, then
        self.last = len(system.model.steps) - 1
        control = system.model.steps[self.last].control
        # As `_Parts.moved` reads the interval, so that it finds these States.
        self.length = (_interval(int(control.get("time_steps", 10))) - 1e-6) * float(control.get("step_size", 0.1))
        self.end, self.before = None, []

    def __call__(self, state) -> None:
        if self.then is not None:
            self.then(state)
        if state.step != self.last:
            return
        self.end = state
        if state.time > state.restart.step_end - self.length:
            try:
                self.before = [_on_host(s) for s in self.before] + [_on_host(state)]
            except Exception:  # no memory: the movement is then not known
                self.before = []
        else:
            self.before = [_displacement(state, state.u)]

    def check(self, linear_solver: str = "auto") -> tuple[str, dict]:
        """(the line, the same as plain values for the record of the run)."""
        try:
            if self.end is None:
                raise ValueError("the run solved no time step of the last analysis step")
            if self.system.reduction is not None:
                raise ValueError("not built for a rigid body with unknowns or a linear constraint")
            found = settled(self.system, self.end, linear_solver, self.before)
            if found.singular:
                raise ValueError("the static stiffness cannot be solved with")
        except (Exception, KeyboardInterrupt) as err:
            # The run has succeeded, whatever stops this.
            reason = (" ".join(str(err).split()) or type(err).__name__).removeprefix("settled: ")
            reason = reason if len(reason) <= 120 else reason[:117] + "..."
            return f"settled: not checked, the run itself is complete ({reason})", {"not_checked": reason}
        return line(found), _values(found)


def _displacement(state, u) -> State:
    return State(state.time, u, step=state.step, restart=RestartRecord(completed=state.restart.completed))


def _on_host(state) -> State:
    return _displacement(state, state.u.to("cpu"))


def _shown(check: SettledCheck):
    """The part to speak of: the farthest from equilibrium for its size, or,
    if all are within the limit, the one that moves most for its size."""
    limit = lambda p: max(SETTLE_TOL * p.displacement, check.nothing, 1e-300)
    part = max(check.parts, key=lambda p: p.distance / limit(p))
    if part.distance > limit(part) or check.movement is None:
        return part, part.distance <= limit(part)
    return max(check.parts, key=lambda p: max(p.distance, p.movement) / limit(p)), True


def line(check: SettledCheck) -> str:
    part, near = _shown(check)
    of = f"part {part.name!r}" if part.name else "the nodes in no part"
    share = (
        f"{100.0 * part.relative:.2g} % of the largest displacement of {of}"
        if part.displacement > check.nothing
        else f"in {of}, which has no displacement to compare with"
    )
    # First order: on a mitral closure 6.6 where the equilibrium was 1.1 away.
    if part.displacement > check.nothing and part.relative > MAX_JUMP:
        share += "; from this far a rough figure"
    limit = f"the limit of {100.0 * SETTLE_TOL:g} %"
    said = f"settled: the end, time {check.time:.6g}, is about {part.distance:.2g} from static equilibrium ({share}), "
    if check.within():
        return said + f"within {limit}"
    if not near:
        return said + f"over {limit}. {ASK}"
    if check.movement is None:
        return said + f"within {limit}, but whether it still moves is not known. {ASK}"
    return said + f"within {limit}, but it moved {part.movement:.2g} just before, so it is not at rest. {ASK}"


def _values(check: SettledCheck) -> dict:
    part, _ = _shown(check)
    return {
        "time": check.time,
        "within": check.within(),
        "limit": SETTLE_TOL,
        "part": part.name,
        "distance": part.distance,
        "displacement": part.displacement,
        "movement": part.movement,
    }
