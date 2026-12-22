# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The size of the first time step an analysis step takes.

A step asks for `step_size`; its time stepper may start with another: not
below its dtmin, not above its dtmax or the load curve of it, its dtmax
itself with dtforce, and less where a must point comes first. Asked of the
Model, so that a run file's `first_step` is refused, and a record made,
before a run (docs/design/run_path.md, section 2).
"""

from __future__ import annotations


def step_length(step) -> float:
    """The length in time of an analysis step (FEAnalysis::Activate, with FEBio's defaults)."""
    return int(step.control.get("time_steps", 10)) * float(step.control.get("step_size", 0.1))


def first_size(model, index: int, value: float | None = None, after=None) -> float:
    """The size of the first time step of the step of place `index`, from
    the time stepper a run makes of its Control (analysis/static.py,
    TimeStepController), so that the two cannot differ.

    Args:
        model: The Model, with the Controls of the run.
        index: The place of the step in `model.steps`.
        value: A `step_size` to ask of, in place of the step's own. The
            step's length stays.
        after: (place, end time) of the step a run's start is in, which
            keeps the end time it had; None for a run from time zero.
    """
    step = model.steps[index]
    size = float(step.control.get("step_size", 0.1)) if value is None else float(value)
    stepper = step.control.child("time_stepper")
    if stepper is None:
        return size
    from .analysis.static import TimeStepController

    place, time = after if after is not None and after[0] < index else (-1, 0.0)
    for earlier in model.steps[place + 1 : index]:
        time += step_length(earlier)
    return float(TimeStepController(stepper, model, size, time + step_length(step)).auto(0, time, size))
