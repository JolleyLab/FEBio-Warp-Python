# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A settled state: how far the end of a dynamic run is from equilibrium,
and an input whose end is settled.

Design note: docs/design/stop_at_rest.md. A row of docs/design/beyond_febio.md.

FEBio counterpart
    None for the check. A step of FEBio ends at its end time
    (FEAnalysis::Solve, m_tend) and nothing ends it at rest. So a settled
    state is the end of an ordinary FEBio input, which `write` makes from
    another input and which FEBio runs as this package does.

The three states of the note
    (a) the end time of the input. The default: nothing here changes a run.
    (b) `settle="dynamic"`: the same input with more time steps.
    (c) `settle="static"`: the same, with a static step after the last one,
        whose state is a root of the static equations under the end loads.

The state to read is that of a run of the written input from its start. `write`
makes that run too, and judges its end, before it writes anything.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from xml.parsers import expat
from xml.sax.saxutils import quoteattr

import numpy as np

from ..assembly.system import SolveError, State, System
from ..io.atomic import replace_file
from ..io.feb import read_feb_string
from ..solvers.linear.warp_linear import solve
from .restart import _restore_terms
from .steps import build_system, check_linear_solver, chosen_linear_solver, run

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
#: For (c): the farthest the static step may move a node from the end of the
#: dynamic one, and the most the model may move in the interval before, as a
#: share of the largest nodal displacement there. From farther away Newton can
#: land on another equilibrium than the one the motion goes to, and a model
#: that passes one at speed goes on to another.
MAX_JUMP = 0.05
#: Settings of the appended static step. The state is to be a root, so its
#: tolerances are its own and not those of the dynamic step.
STATIC_SOLVER = {"dtol": "1e-6", "etol": "1e-10", "max_refs": "50"}


class _Reached(Exception):
    """The search has the State it runs to."""


class NotSettled(SolveError):
    """The search reached its limit without a settled State (decision SR4).
    `state` is the last one, `checks` what the check gave on the way."""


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
                  interval that ends here, from where it is now; 0 at a State
                  of a static step. None where it is not known: the check was
                  not given the States of every time step of the interval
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
        """Whether the State is settled: its distance and its movement within
        `length` if given, else within `tol` of the largest displacement
        (decision SR1). Not where the movement is not known: that State can
        be one of a swing through the equilibrium."""
        limit = length if length is not None else tol * self.displacement
        return self.movement is not None and self.distance <= limit and self.movement <= limit

    def __str__(self) -> str:
        if self.singular:
            return (
                f"time {self.time:.6g}: the static stiffness is singular, so the distance from equilibrium is unknown"
            )
        moved = (
            "whether it moves is not known"
            if self.movement is None
            else f"moved {self.movement:.3g} in the interval before"
        )
        return (
            f"time {self.time:.6g}: about {self.distance:.3g} from static equilibrium at node {self.node}, "
            f"{self.relative:.2g} of the largest displacement {self.displacement:.4g}; {moved}"
        )


def _interval_before(state: State, states: list, length: float) -> list | None:
    """Those of `states` in the interval of `length` that ends at `state`, or
    the one before it if its time step was longer than that. None if a time
    step of the interval is missing, as for the States kept at must points."""
    own = sorted((s for s in states if s.step == state.step and s.time < state.time), key=lambda s: s.time)
    found, number = [], state.restart.completed if state.restart is not None else None
    for s in reversed(own):
        if number is None or s.restart is None or s.restart.completed != number - 1:
            return None
        found.append(s)
        number -= 1
        if s.time <= state.time - length:
            return found
    # The list ends inside the interval: all of the step, or not enough. The
    # State a later step starts from belongs to the step before it.
    return found if found and number <= 1 else None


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
    analysis step is reported beside the distance. Without them the State does
    not count as settled (`SettledCheck.within`).
    """
    time_steps = int(system.model.steps[state.step].control.get("time_steps", 10))
    return _settled(system, state, linear_solver, states, time_steps)


def _settled(system: System, state: State, linear_solver: str, states, time_steps: int) -> SettledCheck:
    """`settled`, with the movement as for a step of `time_steps`: the search
    asks what a run of the input it would write is going to report."""
    check_linear_solver(system, linear_solver)
    linear_solver = chosen_linear_solver(system, linear_solver)
    _check_dependent(system)
    system.set_step(state.step)
    _restore_terms(system, state)
    nodes = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
    has = np.flatnonzero(nodes >= 0)
    nodes = nodes[has]
    largest = lambda x: np.linalg.norm(x[nodes], axis=1)
    movement = _movement(system, state, states, time_steps)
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


def _movement(system: System, state: State, states, time_steps: int) -> float | None:
    """`SettledCheck.movement` at `state`, for a step of `time_steps`."""
    control = system.model.steps[state.step].control
    if str(control.get("analysis", "STATIC")).upper() != "DYNAMIC":
        return 0.0
    size = float(control.get("step_size", 0.1))
    before = _interval_before(state, states or [], (_interval(time_steps) - 1e-6) * size)
    return None if before is None else max(_apart(system, s, state) for s in before)


def _apart(system: System, a: State, b: State) -> float:
    """The largest distance of a node between two States."""
    nodes = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
    return float(np.linalg.norm((a.u.numpy() - b.u.numpy())[nodes[nodes >= 0]], axis=1).max())


def _check_dependent(system: System) -> None:
    if system.reduction is not None:
        raise NotImplementedError(
            "settled: a system with dependent entries (a rigid body with unknowns, a linear constraint) is not built: "
            "the move of the dependent entries is not computed"
        )


def _interval(time_steps: int) -> int:
    """The interval of the search, in time steps of `step_size`."""
    return max(1, math.ceil(INTERVAL * time_steps))


# ---------------------------------------------------------------------------
# the input's XML, edited in place


@dataclass
class _Node:
    """An XML element with the byte positions of its tags in the text."""

    tag: str
    attrs: dict
    start: int
    open_end: int  # after the start tag
    close: int = 0  # where the end tag starts (open_end for <a/>)
    end: int = 0
    children: list = field(default_factory=list)

    def child(self, tag: str):
        return next((c for c in self.children if c.tag == tag), None)

    def all(self, tag: str) -> list:
        return [c for c in self.children if c.tag == tag]


#: Sections whose elements are not needed and can be many.
_NOT_INDEXED = ("Mesh", "MeshData")


def _tag_end(data: bytes, start: int) -> int:
    """The position after the tag that starts at `start`; a ">" may stand in
    a quoted attribute."""
    quote = None
    for i in range(start, len(data)):
        c = data[i : i + 1]
        if quote is not None:
            quote = None if c == quote else quote
        elif c in (b'"', b"'"):
            quote = c
        elif c == b">":
            return i + 1
    raise ValueError("an XML tag does not end")


def _parse(data: bytes) -> _Node:
    """The elements of an XML text with their positions, so that an edit
    replaces the bytes of one element and leaves every other byte."""
    if b"\x00" in data:
        raise ValueError("settle: an input in UTF-16 or UTF-32 is not edited; save it as UTF-8")
    parser = expat.ParserCreate()
    stack, root = [], []
    skipped = 0

    def begin(tag, attrs):
        nonlocal skipped
        if skipped or (len(stack) == 2 and stack[-1].tag in _NOT_INDEXED):
            skipped += 1
            return
        at = parser.CurrentByteIndex
        node = _Node(tag, attrs, at, _tag_end(data, at))
        (stack[-1].children if stack else root).append(node)
        stack.append(node)

    def finish(_tag):
        nonlocal skipped
        if skipped:
            skipped -= 1
            return
        node = stack.pop()
        if data[node.open_end - 2 : node.open_end] == b"/>":
            node.close = node.end = node.open_end
        else:
            node.close = parser.CurrentByteIndex
            node.end = _tag_end(data, node.close)

    parser.StartElementHandler, parser.EndElementHandler = begin, finish
    parser.Parse(data, True)
    return root[0]


def _spliced(data: bytes, edits: list) -> bytes:
    """`data` with each (start, end, new bytes) of `edits` replaced."""
    for start, end, new in sorted(edits, key=lambda e: e[0], reverse=True):
        data = data[:start] + new + data[end:]
    return data


def _text(data: bytes, node: _Node) -> str:
    return data[node.open_end : node.close].decode("latin-1").strip()


def _append(data: bytes, node: _Node, new: bytes) -> tuple:
    """The edit that puts `new` last inside `node`."""
    if node.close == node.open_end and data[node.open_end - 2 : node.open_end] == b"/>":
        opened = data[node.start : node.open_end - 2].rstrip() + b">"
        return (node.start, node.end, opened + new + b"</" + node.tag.encode() + b">")
    return (node.close, node.close, new)


def _with_child(xml: bytes, tag: str, value: str) -> bytes:
    """The element `xml` with the text of its child `tag` set to `value`."""
    node = _parse(xml)
    new = f"<{tag}>{value}</{tag}>".encode()
    child = node.child(tag)
    return _spliced(xml, [_append(xml, node, new) if child is None else (child.start, child.end, new)])


def _named(xml: bytes, name: str) -> bytes:
    """The element `xml` with the attribute `name`."""
    node = _parse(xml)
    attrs = "".join(f" {k}={quoteattr(v)}" for k, v in {**node.attrs, "name": name}.items())
    slash = "/" if xml[node.open_end - 2 : node.open_end] == b"/>" else ""
    return f"<{node.tag}{attrs}{slash}>".encode("ascii", "xmlcharrefreplace") + xml[node.open_end :]


def _slice(data: bytes, node: _Node) -> bytes:
    return data[node.start : node.end]


def _is_damping(node: _Node) -> bool:
    return node.tag == "body_load" and node.attrs.get("type") == "mass damping"


def _is_pressure(node: _Node) -> bool:
    return node.tag == "surface_load" and node.attrs.get("type") == "pressure"


def _static_load(data: bytes, node: _Node) -> bytes:
    """A load as the static step declares it: a pressure with its exact
    stiffness, without which Newton converges only linearly there."""
    xml = _slice(data, node)
    return _with_child(xml, "symmetric_stiffness", "0") if _is_pressure(node) else xml


def _lines(items: list, indent: str) -> bytes:
    return b"".join(b"\n" + indent.encode() + item for item in items)


def _steps(root: _Node) -> list:
    """The elements that hold a Control: each <step>, or the root for an
    input with a Control of its own."""
    sections = root.all("Step")
    steps = [s for section in sections for s in section.children if s.tag == "step"]
    if steps and root.child("Control") is not None:
        raise ValueError("settle: an input with both a Control and a Step section is not read")
    return steps or [root]


def _edited(data: bytes, settle: str, time_steps: int) -> bytes:
    """The written input: `data` with `time_steps` in its last step and, for
    "static", the static step appended (docs/design/stop_at_rest.md, section 3)."""
    root = _parse(data)
    steps = _steps(root)
    control = steps[-1].child("Control")
    child = control.child("time_steps")
    new = f"<time_steps>{time_steps}</time_steps>".encode()
    raised = _append(data, control, new) if child is None else (child.start, child.end, new)
    if settle == "dynamic":
        return _spliced(data, [raised])

    edits, last = [], steps[-1]
    # The static step: one time step, no time stepper, the solver of the last
    # step with its own tolerances.
    solver = control.child("solver")
    solver = b'<solver type="solid"></solver>' if solver is None else _slice(data, solver)
    for tag, value in STATIC_SOLVER.items():
        solver = _with_child(solver, tag, value)
    top = [c for section in root.all("Loads") for c in section.children]
    own = [] if last is root else [c for section in last.all("Loads") for c in section.children]
    # A load of the whole model that must differ between the steps is
    # declared in each of them instead: the damping, which acts in every
    # step but the static one, and a pressure with a symmetrized stiffness.
    moved = [c for c in top if _is_damping(c) or (_is_pressure(c) and not _exact_pressure(data, c))]
    loads = [_static_load(data, c) for c in (*moved, *own) if not _is_damping(c)]
    if any(_is_pressure(c) for c in (*top, *own)):
        # FEBio keeps only the upper triangle of a "symmetric" matrix.
        solver = _with_child(solver, "symmetric_stiffness", "non-symmetric")
    size = control.child("step_size")
    size = "0.1" if size is None else _text(data, size)
    static = [
        b"<Control><analysis>STATIC</analysis><time_steps>1</time_steps>"
        + f"<step_size>{size}</step_size>".encode()
        + solver
        + b"</Control>"
    ]
    if loads:
        static.append(b"<Loads>" + _lines(loads, "\t\t\t\t") + b"\n\t\t\t</Loads>")
    if last is not root:
        bcs = [_slice(data, c) for section in last.all("Boundary") for c in section.children]
        if bcs:
            static.append(b"<Boundary>" + _lines(bcs, "\t\t\t\t") + b"\n\t\t\t</Boundary>")
    numbers = [int(s.attrs.get("id", k + 1)) for k, s in enumerate(steps)] if last is not root else [1]
    appended = f'<step id="{max(numbers) + 1}" name="static">'.encode() + _lines(static, "\t\t\t") + b"\n\t\t</step>"

    edits += [(c.start, c.end, b"") for c in moved]
    declared = [_slice(data, c) for c in moved]
    if last is root:
        # One Control: it becomes the first of two steps.
        text = _spliced(data, [raised])
        first = [_slice(text, _parse(text).child("Control"))]
        if declared:
            first.append(b"<Loads>" + _lines(declared, "\t\t\t\t") + b"\n\t\t\t</Loads>")
        section = (
            b'<Step>\n\t\t<step id="1" name="dynamic">'
            + _lines(first, "\t\t\t")
            + b"\n\t\t</step>\n\t\t"
            + appended
            + b"\n\t</Step>"
        )
        edits.append((control.start, control.end, b""))
        # After every section a step can refer to, before the load curves.
        after = root.child("LoadData") or root.child("Output")
        at = root.close if after is None else after.start
        edits.append((at, at, section + b"\n\t"))
        return _spliced(data, edits)
    edits.append(raised)
    if declared:
        for number, step in enumerate(steps, 1):
            # A named damping gets a name of its own in each later step: C is a
            # parameter, and two of one name are refused (System.parameters).
            # Those without a name are numbered when the system is built.
            declared = [
                _named(_slice(data, c), f"{c.attrs['name']} #{number}")
                if number > 1 and _is_damping(c) and "name" in c.attrs
                else _slice(data, c)
                for c in moved
            ]
            section = step.child("Loads")
            if section is None:
                at = step.child("Control").end
                edits.append((at, at, b"\n\t\t\t<Loads>" + _lines(declared, "\t\t\t\t") + b"\n\t\t\t</Loads>"))
            else:
                edits.append(_append(data, section, _lines(declared, "\t\t\t\t") + b"\n\t\t\t"))
    edits.append((last.end, last.end, b"\n\t\t" + appended))
    return _spliced(data, edits)


def _exact_pressure(data: bytes, node: _Node) -> bool:
    child = node.child("symmetric_stiffness")
    return child is not None and _text(data, child) == "0"


# ---------------------------------------------------------------------------
# what is refused


def _changes_after(controller, time: float, until: float) -> bool:
    """Whether a load controller has another value than at `time` at any
    later time: at all for a load curve, up to `until` for a function."""
    scale = lambda values: 1e-9 * max(1e-300, np.abs(values).max())
    if controller.points is not None:
        t, v = controller.points[:, 0], controller.points[:, 1]
        if len(v) == 0 or np.ptp(v) == 0.0:
            return False
        ends = np.unique(np.concatenate([[time], t[t > time], [max(time, t[-1]) + np.ptp(t)]]))
        if controller.extend == "CONSTANT":
            ends = np.unique(np.concatenate([[time], t[t > time]]))
        elif controller.extend != "EXTRAPOLATE":
            return True  # a curve that is not constant, repeated
    else:
        v, ends = np.array([controller.value(time)]), np.array([time, until])
    # Between the points too: a spline between equal values need not be constant.
    probes = np.concatenate([np.linspace(a, b, 38) for a, b in itertools.pairwise(ends)]) if len(ends) > 1 else []
    base = controller.value(time)
    return any(abs(controller.value(float(x)) - base) > scale(v) for x in probes)


def _check_loads(model, time: float, until: float) -> None:
    for controller in model.load_controllers:
        if _changes_after(controller, time, until):
            raise ValueError(
                f"settle: load controller {controller.id} changes after the end time {time:.6g} of the input, so a "
                "longer run is under other loads (decision SR3 of docs/design/stop_at_rest.md)"
            )


def _check_static(system: System) -> None:
    """What an appended static step cannot hold."""
    model = system.model
    refuse = lambda why: NotImplementedError(f'settle="static": {why}; use settle="dynamic"')
    for term in system.all_terms:
        if getattr(term, "history", False):
            raise refuse(f"{term.name!r} has a material with history, so the settled state is that of its path")
    for record in [*model.contact, *(c for step in model.steps for c in step.contact)]:
        if "sticky" in str(record.type) or float(record.get("fric_coeff", 0.0)) != 0.0:
            raise refuse(f"contact {record.name!r} is sticky or has friction, so the settled state is that of its path")
    last = model.steps[-1]
    for record in (*last.contact, *last.other):
        raise refuse(f"the last step declares {record.tag} {record.name or ''}, which would end with it")
    for record in last.boundary:
        if int(record.get("relative", 0)) != 0:
            raise refuse(f"the last step declares the relative condition {record.name!r}")


# ---------------------------------------------------------------------------
# the search and the written input


@dataclass
class Written:
    """What `write` made.

    path        the written input
    settle      "dynamic" or "static"
    end_time    the end time of the original input
    time        the end time of the last dynamic step of the written input
    time_steps  its `time_steps`; `original_time_steps`, that of the original
    check       the check at the end of the run of the written input, made
                from its start: what `path` gives
    jump        for "static", the farthest a node is, in that run, from where
                the dynamic step left it; None for "dynamic"
    checks      the checks of the search: at the original end time and at each
                interval after it (with a time stepper, at the first State there)
    """

    path: Path
    settle: str
    end_time: float
    time: float
    time_steps: int
    original_time_steps: int
    check: SettledCheck
    jump: float | None
    checks: list


def write(
    source,
    output,
    settle: str = "dynamic",
    settle_tol: float = SETTLE_TOL,
    settle_length: float | None = None,
    max_factor: float = 5.0,
    max_jump: float = MAX_JUMP,
    device=None,
    choices: dict | None = None,
    log=None,
    linear_solver: str = "auto",
    **run_options,
) -> Written:
    """Write an input whose end state is settled, from one that ends moving.

    The search runs the input on past its end time and looks at it at
    intervals. For "dynamic" it looks for the first time at which both the
    distance from equilibrium and the movement over the interval before are
    within the tolerance (`SettledCheck.within`). For "static" it runs the
    static step from there, and looks for the second time in a row that this
    step converges to one State, within the tolerance, with the movement
    before it and the move of the static step both within `max_jump`.

    What is found is a proposal. The input to be written is then run from its
    start, as its user will run it, and written if the end of that run meets
    the same conditions; if not, the search goes on. Made once per model, not
    per evaluation.

    Args:
        source: A FEBio input (.feb) whose last step is dynamic.
        output: The input to write.
        settle: "dynamic", more time steps of the last step; or "static", a
            static step after it as well.
        settle_tol: Settled within this share of the largest nodal displacement.
        settle_length: Settled within this length, in place of `settle_tol`.
        max_factor: The longest last step tried, over its original duration.
        max_jump: For "static": how far a node may move in the static step,
            and in the interval before it, as a share of the largest nodal
            displacement at the end of the dynamic one.
        device: As for `build_system`.
        choices: The run choices of `build_system` (analysis/choices.py), as
            the written input will be run with.
        log: A function for messages, as for `run`.
        linear_solver, run_options: As for `run`.

    Raises:
        NotSettled: If no time within `max_factor` serves.
        ValueError, NotImplementedError: If the input is refused, before any run.
    """
    if settle not in ("dynamic", "static"):
        raise ValueError(f'settle {settle!r}: one of "dynamic", "static"')
    source, output = Path(source), Path(output)
    if output.resolve() == source.resolve():
        raise ValueError("settle: the output is the input itself")
    say = log or (lambda *_: None)
    data = source.read_bytes()
    model = read_feb_string(data)
    steps = [(int(s.control.get("time_steps", 10)), float(s.control.get("step_size", 0.1))) for s in model.steps]
    count, size = steps[-1]
    index = len(steps) - 1
    end_time = sum(n * dt for n, dt in steps)
    _check_loads(model, end_time, end_time + (max_factor - 1.0) * count * size)
    build = lambda data: build_system(read_feb_string(data), device=device, **(choices or {}))
    system = build_system(model, device=device, **(choices or {}))
    system.set_step(index)
    if system.time_integration is None:
        raise ValueError("settle: the last step of the input is static, so its end is an equilibrium already")
    _check_dependent(system)
    if settle == "static":
        _check_static(system)
    options = {"linear_solver": linear_solver, **run_options}
    interval, limit = _interval(count), math.floor(max_factor * count)
    step_start = end_time - count * size
    # The search runs the longest input it can write, and leaves its last
    # dynamic step by an exception: nothing clips a time step on the way.
    system = build(_edited(data, settle, limit))
    recent = deque()

    def keep(s, until=math.inf):
        if s.step != index:
            return
        recent.append(s)
        # Those of the last interval and the one before: a State holds device arrays.
        while len(recent) > 2 and recent[1].time < s.time - (_interval(limit) + 1) * size:
            recent.popleft()
        if s.time >= until - 1e-9 * size:
            raise _Reached

    def advance(start, until):
        """The first State of the last dynamic step at or after `until`."""
        try:
            run(system, log=log, start=start, on_state=lambda s: keep(s, until), **options)
        except _Reached:
            return recent[-1]
        raise SolveError(f"settle: the run ended before time {until:.6g}")

    def static_end(state):
        """The end of the static step from `state`, as if the dynamic one ended there; None if it fails."""
        last = []
        record = dataclasses.replace(state.restart, step_end=state.time)
        try:
            run(
                system,
                log=log,
                start=dataclasses.replace(state, restart=record),
                on_state=lambda s: last.append(s) if s.step > index else None,
                **options,
            )
        except SolveError as err:
            say(f"settle: the static step does not converge from time {state.time:.6g}: {err}")
            return None
        return last[-1]

    def limit_at(state, share):
        nodes = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
        return share * float(np.linalg.norm(state.u.numpy()[nodes[nodes >= 0]], axis=1).max())

    def near(root, state, n):
        """Whether the static step stayed at the equilibrium the motion goes to, as far as lengths tell."""
        jump, moved = _apart(system, root, state), _movement(system, state, recent, n)
        if moved is not None and max(jump, moved) <= limit_at(state, max_jump):
            return True
        say(
            f"settle: at time {state.time:.6g} the static step moves a node by {jump:.3g}, the interval before by "
            f"{moved if moved is None else format(moved, '.3g')}: over max_jump, not accepted"
        )
        return False

    def same(a, b):
        return _apart(system, a, b) <= (settle_length if settle_length is not None else limit_at(b, settle_tol))

    def whole(n, root):
        """The input with `n` time steps, run from its start: its text, check
        and jump; None if its end does not meet the conditions."""
        text = _edited(data, settle, n)
        written = build(text)
        last = []
        recent.clear()

        def on_state(s):
            keep(s)
            last[:] = [s]

        try:
            run(written, log=log, on_state=on_state, **options)
        except SolveError as err:
            say(f"settle: the input with {n} time steps does not run to its end: {err}")
            return None
        check = _settled(written, last[0], linear_solver, recent, n)
        say(f"settle: the input with {n} time steps, run from its start: {check}")
        if settle == "dynamic":
            return (text, check, None) if check.within(settle_tol, settle_length) else None
        if not (near(last[0], recent[-1], n) and same(last[0], root)):
            return None
        return text, check, _apart(written, last[0], recent[-1])

    n, step, checks, state, root = count, interval, [], None, None
    while True:
        state = advance(state, step_start + n * size)
        # With a time stepper the State can lie beyond: so many steps end there.
        n = min(limit, max(n, math.ceil((state.time - step_start) / size - 1e-6)))
        checks.append(_settled(system, state, linear_solver, recent, n))
        say(f"settle: {checks[-1]}")
        if settle == "dynamic":
            proposed = checks[-1].within(settle_tol, settle_length)
        else:
            before, root = root, static_end(state)
            if root is not None and not near(root, state, n):
                root = None
            proposed = root is not None and before is not None and same(root, before)
        if proposed:
            held = list(recent)
            found = whole(n, root)
            if found is not None:
                break
            # Each whole run that fails doubles the way to the next.
            recent.clear()
            recent.extend(held)
            step *= 2
        if n + step > limit:
            err = NotSettled(
                f"settle: not settled within {max_factor:g} times the duration of the last step; at the last check, "
                f"{checks[-1]}"
                + ("" if settle == "dynamic" else "; no static step from there or before was accepted (see the log)")
            )
            err.state, err.checks = state, checks
            raise err
        n += step
    text, check, jump = found
    replace_file(output, text)
    say(f"settle: wrote {output}: {n} time steps in the last dynamic step, {count} before")
    return Written(output, settle, end_time, step_start + n * size, n, count, check, jump, checks)
