# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The line `run` of the command line ends with where the last step is
dynamic: whether the end is settled, and how far from static equilibrium it is
(settle.py, `settled`). Above MAX_JUMP of the part's displacement that distance
is too rough to print; the record of the run has it, marked.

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
        time_steps, size = int(control.get("time_steps", 10)), float(control.get("step_size", 0.1))
        self.duration = time_steps * size
        # As `_Parts.moved` reads the interval, so that it finds these States.
        self.length = (_interval(time_steps) - 1e-6) * size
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
        # From the first State the movement was taken over: longer than the
        # interval where a time step was.
        span = (self.end.time - self.before[0].time) / self.duration if self.before else None
        return line(found, span), _values(found)


def _displacement(state, u) -> State:
    return State(state.time, u, step=state.step, restart=RestartRecord(completed=state.restart.completed))


def _on_host(state) -> State:
    return _displacement(state, state.u.to("cpu"))


def _shown(check: SettledCheck):
    """(the part to speak of, whether its distance is within the limit): the
    farthest from equilibrium for its size, or, if all are within the limit,
    the one that moves most for its size."""
    limit = lambda p: max(SETTLE_TOL * p.displacement, check.nothing, 1e-300)
    part = max(check.parts, key=lambda p: p.distance / limit(p))
    if part.distance > limit(part) or check.movement is None:
        return part, part.distance <= limit(part)
    return max(check.parts, key=lambda p: max(p.distance, p.movement) / limit(p)), True


def _rough(check: SettledCheck, part) -> bool:
    """Whether the distance is a rough figure: it is of first order, and on a
    mitral closure 6.5 where the equilibrium was 1.1 away. Also where the part
    has no displacement to say what is far."""
    if part.displacement <= check.nothing:
        return part.distance > check.nothing
    return part.relative > MAX_JUMP


def line(check: SettledCheck, span: float | None = None) -> str:
    """The line; `span` is the share of the last step the movement is over."""
    part, near = _shown(check)
    of = f"part {part.name!r}" if part.name else "the nodes in no part"
    at = f"At the end, time {check.time:.6g}, "
    if check.movement is None or span is None:
        moved = "whether it still moves is not known"
    else:
        moved = f"{of} moved {part.movement:.2g} in the last {100.0 * span:.2g} % of the step"
    if _rough(check, part):
        if part.displacement <= check.nothing:
            where = f"{of} is not in static equilibrium, and has no displacement of its own to say how far it is"
        else:
            where = "the model is still far from static equilibrium, too far to say how far"
        return f"settled: no. {at}{where}. {moved[0].upper()}{moved[1:]}. {ASK}"
    said = f"{at}the model is about {part.distance:.2g} from static equilibrium, "
    if part.displacement > check.nothing:
        said += f"{100.0 * part.relative:.2g} % of the largest displacement of {of} (limit {100.0 * SETTLE_TOL:g} %)"
    else:
        said += f"in {of}, which has no displacement of its own"
    if check.within():
        return f"settled: yes. {said}."
    if not near:
        return f"settled: no. {said}. {ASK}"
    verdict = "not known" if check.movement is None else "no"
    return f"settled: {verdict}. {said}, but {moved}. {ASK}"


def _values(check: SettledCheck) -> dict:
    part, _ = _shown(check)
    return {
        "time": check.time,
        "within": check.within(),
        "limit": SETTLE_TOL,
        "part": part.name,
        "distance": part.distance,
        "distance_is_rough": _rough(check, part),
        "displacement": part.displacement,
        "movement": part.movement,
    }
