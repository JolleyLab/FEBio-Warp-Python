"""Small inputs for the slide-line by augmented Lagrangian (handoff AM, part AM3, December 2026).

Each is a slide-line input of generate.py with `laugon` 1 and a `tolerance`
above zero, so that FESlideLineConstraint::Augment adds a multiplier per
primary node (the inputs as stored have `tolerance` 0, which with PENALTY
has no effect):

    sl_al_fixed_curve   sl_fixed_curve (a shell edge drawn onto a fixed
                        curve) with `tolerance` TOLERANCE
    sl_al_moving_curve  sl_moving_curve (the secondary line on a deformable
                        part) the same way

The references come from FEBio at e71ed38 (develop, December 1, 2026), the
commit with the linearization of the slide-line force that is the tangent
here; its Augment is the same as at e4df3f8 (`febio_dev/`).
"""

from __future__ import annotations

import re

#: The augmentation tolerance of the two inputs.
TOLERANCE = 0.01


def _auglag(text: str, tolerance: float = TOLERANCE) -> str:
    """`text` with its one slide-line constraint in augmented Lagrangian form."""
    assert text.count('type="slide-line"') == 1
    head, rest = text.split('type="slide-line"', 1)
    body, tail = rest.split("</constraint>", 1)
    body, n = re.subn(r"<laugon>[^<]*</laugon>", "<laugon>1</laugon>", body)
    assert n == 1
    body, n = re.subn(r"<tolerance>[^<]*</tolerance>", f"<tolerance>{tolerance:g}</tolerance>", body)
    assert n == 1
    return head + 'type="slide-line"' + body + "</constraint>" + tail


def _comment(text: str, note: str) -> str:
    return text.replace("<!--\n", "<!--\n" + note.strip() + "\n\n", 1)


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    from generate import slide_line_fixed_curve, slide_line_moving_curve

    note = f"with laugon 1 and tolerance {TOLERANCE:g} (generate_slide_line_auglag.py)."
    tags = ["slide-line", "augmented Lagrangian", "Edge", "elastic-shell"]
    return {
        "sl_al_fixed_curve": (_comment(_auglag(slide_line_fixed_curve()), "sl_fixed_curve " + note), 2, tags),
        "sl_al_moving_curve": (_comment(_auglag(slide_line_moving_curve()), "sl_moving_curve " + note), 2, tags),
    }


#: FEBio's augmentation reports and iterations of these inputs, read from
#: FEBio's logs (`reports`), for tests/test_slide_line_auglag.py.
REPORTS = "febio_dev/sl_al_reports.json"


def reports(logs: list[str]) -> dict:
    """{case: {"iterations": FEBio's total, "reports": [[normal force, gap function], ...]}}
    from FEBio logs named <case>.log (FESlideLineConstraint::Augment prints
    "slide line # n").

    Usage: python generate_slide_line_auglag.py <log> ... (writes REPORTS)."""
    import pathlib

    out = {}
    for log in logs:
        path = pathlib.Path(log)
        text = path.read_text()
        totals = re.findall(r"Total number of equilibrium iterations \.+ : (\d+)", text)
        found = re.findall(
            r"slide line # \d+\n.*?\n    normal force :\s+(\S+)[^\n]*\n    gap function :\s+(\S+)", text
        )
        out[path.stem] = {"iterations": int(totals[-1]), "reports": [[float(a), float(b)] for a, b in found]}
    return out


if __name__ == "__main__":
    import json
    import pathlib
    import sys

    target = pathlib.Path(__file__).resolve().parent / REPORTS
    target.write_text(json.dumps(reports(sys.argv[1:])) + "\n")
    print(f"wrote {target}")
