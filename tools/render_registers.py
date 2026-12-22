# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Render the generated parts of docs/design/deviations.md and docs/solver_options.md from the code.

Section 0 of deviations.md ("Defaults, and FEBio's value for each") is the
table of the run choices of `src/febio_warp/analysis/choices.py`: one row per
`Choice`, with its default, FEBio's value (and FEBio 4.13.0's where it
differs), the value of the `febio_warp` preset, a clause on each other value
(`Choice.brief`) and the rows that describe the difference: ids of this
note plain, ids of the register of additions (beyond_febio.md) as links. It
sits between two marker comments and is not edited by hand: edit
`choices.py`, then run this script.

The table of the built-in linear presets under "## Presets" of
docs/solver_options.md is `choices.presets_table()`, rendered from
LINEAR_PRESETS and LINEAR_PRESET_INFO: edit those, then run this script.

Usage:
    uv run tools/render_registers.py           # write the file
    uv run tools/render_registers.py --check   # exit 1, with a diff, if a file is not current

`tests/test_registers_rendered.py` runs the check in the ci tier, and
`tests/test_solver_options_doc.py` compares the presets table.
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import sys

from febio_warp.analysis.choices import (
    CHOICES,
    DEFAULTS,
    FEBIO,
    FEBIO_4_13,
    FEBIO_WARP,
    LINEAR_PRESETS,
    PRESETS,
    presets_table,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEVIATIONS = ROOT / "docs" / "design" / "deviations.md"
SOLVER_OPTIONS = ROOT / "docs" / "solver_options.md"
PRESETS_HEADING = "\n## Presets\n"
BEGIN = "<!-- BEGIN GENERATED: choices (tools/render_registers.py; edit analysis/choices.py, not this table) -->"
END = "<!-- END GENERATED: choices -->"

#: The name in `choices.py` of each preset of PRESETS.
PRESET_CONSTANTS = {"febio": "FEBIO", "febio_4_13": "FEBIO_4_13", "febio_warp": "FEBIO_WARP"}


def _value(v: str) -> str:
    return f'`"{v}"`'


def _flag(argument: str) -> str:
    """The option of `python -m febio_warp run` for an argument (__main__.py)."""
    return "--" + argument.replace("_", "-")


#: Where a row id of the register of additions (A1, A2, ...) links to.
REGISTER_LINK = "beyond_febio.md#2-the-register"


def _row(row_id: str) -> str:
    """A row id: one of the register of additions links to it; one of deviations.md stays plain."""
    return f"[{row_id}]({REGISTER_LINK})" if row_id.startswith("A") else row_id


def _areas(arguments) -> str:
    return ", ".join(c.area for c in CHOICES if c.argument in arguments)


def render_choices() -> str:
    """The generated block of section 0, markers included."""
    lines = [BEGIN, ""]
    off = [a for a in DEFAULTS if DEFAULTS[a] != FEBIO[a]]
    if off:
        lines.append(f"The default is not FEBio's value in {len(off)} of {len(CHOICES)} areas: {_areas(off)}.")
    else:
        lines.append(f"The default is FEBio's value in every one of the {len(CHOICES)} areas.")
    earlier = [a for a in FEBIO if FEBIO_4_13[a] != FEBIO[a]]
    preset = [a for a in DEFAULTS if FEBIO_WARP[a] != DEFAULTS[a]]
    lines.append("")
    lines.append(
        f"FEBio 4.13.0, which most stored references were made with, differs from FEBio develop in {len(earlier)}: "
        f"{_areas(earlier)}. The preset of this code differs from the defaults in {len(preset)}: {_areas(preset)}."
    )
    lines.append("")
    lines.append(
        "Each argument of `build_system` below is also an option of `python -m febio_warp run`, as shown. Presets: "
        + ", ".join(f"`--preset {name}` (`{PRESET_CONSTANTS[name]}`)" for name in PRESETS)
        + ". Linear presets (`--linear-preset`, `LINEAR_PRESETS`) set `contact_pattern`: "
        + ", ".join(f"`{name}` {_value(p['contact_pattern'])}" for name, p in LINEAR_PRESETS.items())
        + "."
    )
    lines += [
        "",
        "| Area | Argument, option | Default | FEBio's | `febio_warp` | Other values | Rows |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in CHOICES:
        febio = _value(c.febio)
        if c.febio_4_13 and c.febio_4_13 != c.febio:
            febio += f"; 4.13.0: {_value(c.febio_4_13)}"
        others = []
        for v in c.values:
            if v == c.default:
                continue
            clause = f"{_value(v)}: {c.brief[v]}"
            if v in c.changes_model:
                clause += " (changes the model)"
            others.append(clause)
        cells = [
            c.area,
            f"`{c.argument}`, `{_flag(c.argument)}`",
            _value(c.default),
            febio,
            _value(FEBIO_WARP[c.argument]),
            "; ".join(others),
            ", ".join(_row(r) for r in c.rows),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", END]
    return "\n".join(lines)


def render(text: str) -> str:
    """`text`, the contents of deviations.md, with the generated block replaced."""
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise SystemExit(f"{DEVIATIONS}: expected one of each marker:\n{BEGIN}\n{END}")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return head + render_choices() + tail


def render_solver_options(text: str) -> str:
    """`text`, the contents of solver_options.md, with the table under
    "## Presets" replaced by `presets_table()`; the rest stays as written."""
    if text.count(PRESETS_HEADING) != 1:
        raise SystemExit(f"{SOLVER_OPTIONS}: expected one '## Presets' section")
    head, section = text.split(PRESETS_HEADING, 1)
    body, sep, tail = section.partition("\n## ")
    lines = body.split("\n")
    rows = [i for i, line in enumerate(lines) if line.startswith("|")]
    if not rows or rows != list(range(rows[0], rows[-1] + 1)):
        raise SystemExit(f"{SOLVER_OPTIONS}: expected one table under '## Presets'")
    lines[rows[0] : rows[-1] + 1] = presets_table().split("\n")
    return head + PRESETS_HEADING + "\n".join(lines) + sep + tail


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 with a diff if a file is not current")
    args = parser.parse_args(argv)
    status = 0
    for path, rendered in ((DEVIATIONS, render), (SOLVER_OPTIONS, render_solver_options)):
        text = path.read_text()
        new = rendered(text)
        if new == text:
            continue
        if args.check:
            rel = path.relative_to(ROOT)
            sys.stdout.writelines(difflib.unified_diff(text.splitlines(True), new.splitlines(True), str(rel), str(rel)))
            print(f"\n{rel} is not current: run `uv run tools/render_registers.py`.")
            status = 1
        else:
            path.write_text(new)
    return status


if __name__ == "__main__":
    sys.exit(main())
