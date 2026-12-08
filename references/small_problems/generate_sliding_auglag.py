"""Small inputs for shape enforcement by augmented Lagrangian (handoff AM, part AM2, December 2026).

Each is `se_patch_to_target` of generate.py (a Lee-Sacks shell patch drawn
onto a fixed rigid surface by `sliding-elastic` with `tension` 1, the
enforcement of FEBio FINESSE in small) with `laugon` 1, so that
FESlidingElasticInterface::Augment adds a multiplier per integration point:

    se_al_patch_to_target       `smooth_aug` 0, `tolerance` 0.1, `gaptol` 0,
                                `maxaug` 10: ten time steps, the first two
                                of which end at `maxaug`
    se_al_patch_to_quad_target  the same on the quad4 target
    se_al_smooth_shells         `smooth_aug` 1, as the public FINESSE inputs
                                set it: on shells FEBio sets every multiplier
                                to zero at each augmentation, and the run is
                                the penalty run
    se_al_dome_gaptol           a dome-shaped target that meets the pinned
                                edges, so the whole patch can reach it;
                                `tolerance` 0 and `gaptol` GAPTOL, which
                                alone decides when a time step has converged
    se_al_two_steps             the penalty interface declared in step 1, an
                                augmented one (`smooth_aug` 0) on the same
                                surfaces declared in step 2: the augmented
                                step after the penalty, as the FINESSE paper
                                describes it (arXiv 2407.09629, section
                                2.1.2). The interface of step 1 stops acting
                                at the end of its step, and step 2 starts
                                from its state with multipliers zero
                                (docs/design/shape_enforcement.md, section 3)

And for the outputs (handoff AM, part AM4), the plot file of each form with
FEBio's contact variables in it (`contact force`, `contact pressure`,
`contact traction`, `contact gap`), kept beside the reference:

    se_plot_patch_to_target     se_patch_to_target (penalty)
    se_al_plot_patch_to_target  se_al_patch_to_target
"""

from __future__ import annotations

import math
import re

#: The largest gap allowed in se_al_dome_gaptol, mm.
GAPTOL = 0.02


def _set(text: str, name: str, value: str) -> str:
    new, n = re.subn(rf"<{name}>[^<]*</{name}>", f"<{name}>{value}</{name}>", text)
    assert n == 1, name
    return new


def _contact(text: str) -> str:
    return re.search(r"\t<Contact>.*?</Contact>\n", text, re.S).group(0)


def _auglag(text: str, smooth: int = 0, tolerance: str = "0.1", gaptol: str = "0") -> str:
    """`text` with its one sliding-elastic interface in augmented Lagrangian form."""
    block = _contact(text)
    new = _set(block, "laugon", "1")
    new = _set(new, "smooth_aug", str(smooth))
    new = _set(new, "tolerance", tolerance)
    new = _set(new, "gaptol", gaptol)
    return text.replace(block, new)


def _comment(text: str, note: str) -> str:
    """`text` with `note` in front of the description in its comment."""
    return text.replace("<!--\n", "<!--\n" + note.strip() + "\n\n", 1)


def _dome(x: float, y: float) -> float:
    """A dome over the 10 mm patch, zero on its edges."""
    return 0.8 * math.sin(math.pi * x / 10.0) * math.sin(math.pi * y / 10.0)


def _indent(block: str, n: int) -> str:
    return "".join("\t" * n + line if line.strip() else line for line in block.splitlines(True))


def _two_steps(text: str) -> str:
    """The penalty interface in a step 1 of the input's ten time steps, and
    an augmented one on the same surface pair in a step 2 of two time steps
    of 0.5 (the penalty's load curve is held at its end value)."""
    contact = _contact(text)
    control = re.search(r"\t<Control>.*?</Control>\n", text, re.S).group(0)
    augmented = _contact(_auglag(text)).replace('name="enforce"', 'name="enforce_aug"')
    control2 = control.replace("<time_steps>10</time_steps>", "<time_steps>2</time_steps>").replace(
        "<step_size>0.1</step_size>", "<step_size>0.5</step_size>"
    )

    def step(i, name, ctrl, extra):
        return f'\t\t<step id="{i}" name="{name}">\n' + _indent(ctrl, 2) + _indent(extra, 2) + "\t\t</step>\n"

    steps = (
        "\t<Step>\n"
        + step(1, "penalty", control, contact)
        + step(2, "augment", control2, augmented)
        + "\t</Step>\n"
    )
    return text.replace(control, "").replace(contact, "").replace("\t<Output>", steps + "\t<Output>")


#: The plot variables the two output cases add.
PLOT_VARIABLES = ("contact force", "contact pressure", "contact traction", "contact gap")


def _plot(text: str) -> str:
    """`text` with PLOT_VARIABLES added to its plot file."""
    anchor = '\t\t\t<var type="reaction forces"/>\n'
    assert text.count(anchor) == 1
    return text.replace(anchor, anchor + "".join(f'\t\t\t<var type="{v}"/>\n' for v in PLOT_VARIABLES))


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    from generate import shell_patch_to_rigid_target

    tags = ["sliding-elastic", "tension", "augmented Lagrangian", "rigid body", "elastic-shell"]
    return {
        "se_al_patch_to_target": (
            _comment(_auglag(shell_patch_to_rigid_target()),
                     "se_patch_to_target with laugon 1, smooth_aug 0, tolerance 0.1 (generate_sliding_auglag.py)."),
            2, tags + ["maxaug"]),
        "se_al_patch_to_quad_target": (
            _comment(_auglag(shell_patch_to_rigid_target(facets="quad4")),
                     "se_patch_to_quad_target with laugon 1, smooth_aug 0, tolerance 0.1 (generate_sliding_auglag.py)."),
            2, tags + ["quad4 target"]),
        "se_al_smooth_shells": (
            _comment(_auglag(shell_patch_to_rigid_target(), smooth=1),
                     "se_patch_to_target with laugon 1 and smooth_aug 1 on shells (generate_sliding_auglag.py)."),
            2, tags + ["smooth_aug"]),
        "se_al_dome_gaptol": (
            _comment(_auglag(shell_patch_to_rigid_target(height=_dome), tolerance="0", gaptol=f"{GAPTOL:g}"),
                     f"A dome target that meets the pinned edges; laugon 1, smooth_aug 0, tolerance 0, gaptol "
                     f"{GAPTOL:g} (generate_sliding_auglag.py)."),
            2, tags + ["gaptol"]),
        "se_al_two_steps": (
            _comment(_two_steps(shell_patch_to_rigid_target()),
                     "se_patch_to_target in two steps: the penalty interface declared in step 1, an augmented one "
                     "(laugon 1, smooth_aug 0) declared in step 2 (generate_sliding_auglag.py)."),
            2, tags + ["multiple steps"]),
        "se_plot_patch_to_target": (
            _comment(_plot(shell_patch_to_rigid_target()),
                     "se_patch_to_target with FEBio's contact plot variables (generate_sliding_auglag.py)."),
            2, ["sliding-elastic", "tension", "rigid body", "elastic-shell", "plot file"]),
        "se_al_plot_patch_to_target": (
            _comment(_plot(_auglag(shell_patch_to_rigid_target())),
                     "se_al_patch_to_target with FEBio's contact plot variables (generate_sliding_auglag.py)."),
            2, tags + ["plot file"]),
    }  # fmt: skip


#: FEBio's augmentation reports and iterations of these inputs, read from
#: FEBio's logs (`reports`), for tests/test_sliding_elastic_auglag.py.
REPORTS = "febio/se_al_reports.json"


def reports(logs: list[str]) -> dict:
    """{case: {"iterations": FEBio's total of equilibrium iterations,
    "reports": [[D multiplier, maximum gap], ...]}} from FEBio logs named
    <case>.log, every report in order (FESlidingElasticInterface::Augment
    prints "sliding interface # n").

    Usage: python generate_sliding_auglag.py <log> ... (writes REPORTS)."""
    import pathlib

    out = {}
    for log in logs:
        path = pathlib.Path(log)
        text = path.read_text()
        totals = re.findall(r"Total number of equilibrium iterations \.+ : (\d+)", text)
        found = re.findall(
            r"sliding interface # \d+\n.*?\n    D multiplier :\s+(\S+)[^\n]*\n    maximum gap  :\s+(\S+)", text
        )
        out[path.stem] = {
            "iterations": int(totals[-1]),
            "reports": [[float(a), float(b)] for a, b in found],
        }
    return out


if __name__ == "__main__":
    import json
    import pathlib
    import sys

    target = pathlib.Path(__file__).resolve().parent / REPORTS
    target.write_text(json.dumps(reports(sys.argv[1:])) + "\n")
    print(f"wrote {target}")
