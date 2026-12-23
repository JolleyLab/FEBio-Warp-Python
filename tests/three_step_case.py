# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A generated input of three analysis steps, for the tests of the run file.

The hex block of references/small_meshes, pulled in three steps: step 1 of
5 x 0.2 with no time stepper, then steps 2 and 3 of 20 x 0.01 with one
(dtmax 0.01, dtol 0.01). The pull goes on to time 3, past the end at 1.4.

This file is not a test module: unittest discovery looks for test*.py.
"""

import contextlib
import io
import pathlib
import re
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEX = ROOT / "references" / "small_meshes" / "hex_block.feb"
STEPPER = (
    '<time_stepper type="default"><max_retries>10</max_retries><opt_iter>30</opt_iter>'
    "<dtmin>0.001</dtmin><dtmax>0.01</dtmax><aggressiveness>0</aggressiveness><cutback>0.5</cutback>"
    "<dtforce>0</dtforce></time_stepper>"
)
#: The load curve with a jump the block cannot carry: the same line up to
#: t = 1.05, then the top pushed through the bottom at t = 1.06.
JUMP = ("<pt>3.0,1.0</pt>", "<pt>1.05,0.35</pt><pt>1.06,-2.0</pt><pt>3.0,-2.0</pt>")


def three_steps() -> str:
    """The text of the input."""
    text = HEX.read_text()
    control = re.search(r"\t<Control>.*?</Control>\n", text, re.S).group(0)
    first = control.replace("<time_steps>10<", "<time_steps>5<").replace("<step_size>0.1<", "<step_size>0.2<")
    later = (
        control.replace("<time_steps>10<", "<time_steps>20<")
        .replace("<step_size>0.1</step_size>", f"<step_size>0.01</step_size>{STEPPER}")
        .replace("<dtol>1e-08<", "<dtol>0.01<")
    )
    steps = "".join(
        f'\t\t<step id="{i}" name="s{i}">\n{c}\t\t</step>\n' for i, c in enumerate((first, later, later), start=1)
    )
    text = text.replace(control, "").replace("\t<LoadData>", f"\t<Step>\n{steps}\t</Step>\n\t<LoadData>")
    return text.replace('<value lc="1">0.3<', '<value lc="1">0.9<').replace("<pt>1.0,1.0</pt>", "<pt>3.0,1.0</pt>")


def edit_by_hand(text: str, edits: dict) -> str:
    """`text` with, in each step of `edits`, the value of each tag replaced:
    {step id: [(tag, value as written, new value)]}."""
    for n, changes in edits.items():
        start = text.index(f'<step id="{n}"')
        end = text.index("</step>", start)
        part = text[start:end]
        for tag, old, new in changes:
            assert part.count(f"<{tag}>{old}</{tag}>") == 1, (n, tag)
            part = part.replace(f"<{tag}>{old}</{tag}>", f"<{tag}>{new}</{tag}>")
        text = text[:start] + part + text[end:]
    return text


class Ran:
    """What one call of the command line did: its exit code and text, and,
    where it reached the run, the arguments of `run`, the Model, the counts
    of each step and the converged States ((time, u) in FP64)."""

    def __init__(self):
        self.code, self.text, self.arguments, self.model, self.results = None, "", None, None, None
        self.states = []

    @property
    def counts(self):
        return [(c.step, c.time_steps, c.iterations, c.retries) for c in self.results.counts]


def command(argv, fails=None) -> Ran:
    """`febio_warp` with `argv`, its run watched. `fails`: the exception the
    run is expected to end in, which is caught."""
    from febio_warp.__main__ import main
    from febio_warp.analysis import steps

    real, ran, out = steps.run, Ran(), io.StringIO()

    def watched(system, **kwargs):
        ran.arguments, ran.model = dict(kwargs), system.model
        ran.results = kwargs.get("results")
        given = kwargs.pop("on_state", None)

        def on_state(state):
            ran.states.append((state.time, state.u.numpy()))
            if given is not None:
                given(state)

        return real(system, on_state=on_state, **kwargs)

    expected = contextlib.suppress(fails) if fails is not None else contextlib.nullcontext()
    with mock.patch.object(steps, "run", watched), contextlib.redirect_stdout(out), expected:
        ran.code = main([str(a) for a in argv])
    ran.text = out.getvalue()
    return ran
