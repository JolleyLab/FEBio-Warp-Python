"""Small inputs for sticky contact by augmented Lagrangian (Handoff AG, piece AG4e, December 2026).

Each is a sticky input of generate.py with `laugon` AUGLAG, so that FEBio's
FEStickyInterface::Augment adds the Lagrange multipliers of the nodes:

    sa_block_on_slab    st_block_on_slab (a deformable primary on a face of
                        solid elements, no release) with laugon AUGLAG and
                        `tolerance` 0.01
    sa_block_released   st_block_released (`max_traction` 0.2, `snap_tol`
                        0.004) the same way: the release test and the cap
                        of the force see the multiplier
    sa_grasp_quad4      st_grasp_quad4 (a rigid arm with a quad4 face that
                        turns up into a shell patch) with laugon 1 (the
                        number) and `tolerance` 0.01
    sa_mc_clip_c        mc_clip_c of generate_clip.py (the mini clip through
                        its third step, in which two sticky interfaces
                        declared in the step grasp the strips) with both
                        interfaces AUGLAG, `tolerance` 0.01, `minaug` 0 and
                        `maxaug` 10. With the settings of the published
                        model as mc_clip_c has them (`tolerance` 1e-6,
                        `minaug` 2, `maxaug` 20) FEBio develop takes 23230
                        iterations in the third step, mostly at `maxaug`,
                        cuts time steps and stops (ERROR TERMINATION)
"""

from __future__ import annotations


def _auglag(text: str, laugon: str = "AUGLAG", tolerance: str = "0.01", extra: str = "") -> str:
    """`text` with its one sticky interface in augmented Lagrangian form."""
    import re

    assert text.count('type="sticky">') == 1
    head, rest = text.split('type="sticky">', 1)
    body, tail = rest.split("</contact>", 1)
    body = re.sub(r"\t*<laugon>[^<]*</laugon>\n?", "", body)
    body = re.sub(r"\t*<tolerance>[^<]*</tolerance>\n?", "", body)
    body = re.sub(r"\t*<minaug>[^<]*</minaug>\n?", "", body)
    body = re.sub(r"\t*<maxaug>[^<]*</maxaug>\n?", "", body)
    settings = (
        f"\n\t\t\t<laugon>{laugon}</laugon>\n\t\t\t<tolerance>{tolerance}</tolerance>\n"
        f"\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>{extra}"
    )
    return head + 'type="sticky">' + settings + body + "</contact>" + tail


def _all_auglag(text: str) -> str:
    """`text` with every sticky interface in augmented Lagrangian form, as `_auglag` sets one."""
    import re

    parts = re.split(r'(type="sticky">.*?</contact>)', text, flags=re.S)
    assert len(parts) > 1
    return "".join(_auglag(p) if p.startswith('type="sticky">') else p for p in parts)


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    from generate import RELEASE, sticky_block_on_slab, sticky_grasp
    from generate_clip import mini_clip

    return {
        "sa_block_on_slab": (
            _auglag(sticky_block_on_slab()), 2,
            ["sticky", "augmented Lagrangian", "deformable primary", "solid secondary"]),
        "sa_block_released": (
            _auglag(sticky_block_on_slab(max_traction=RELEASE[0], snap_tol=RELEASE[1])), 2,
            ["sticky", "augmented Lagrangian", "max_traction", "snap_tol"]),
        "sa_grasp_quad4": (
            _auglag(sticky_grasp(primary="quad4"), laugon="1"), 2,
            ["sticky", "augmented Lagrangian", "rigid body", "rigid_rotation"]),
        "sa_mc_clip_c": (
            _all_auglag(mini_clip("c")), 2,
            ["sticky", "augmented Lagrangian", "contact potential", "rigid revolute joint", "mass damping",
             "elastic-shell", "dynamic", "rigid_displacement", "multiple steps"]),
    }  # fmt: skip


#: The augmentation reports of FEBio's sticky interfaces, read from FEBio's
#: logs of these inputs (`reports`), for tests/test_sticky_auglag.py.
REPORTS = "febio_dev/sa_reports.json"
#: The mini clip's reports are kept through this time: FEBio develop's own
#: runs with 4 and with 8 threads part at the next time step.
CLIP_UNTIL = 0.0288644  # FEBio prints the time of a step to 6 digits


def reports(logs: list[str]) -> dict:
    """{case: {"interface 1": [[normal force change, gap norm], ...], ...}}
    from FEBio logs named <case>.log, in order, reports of failed time steps
    included (FEStickyInterface::Augment prints "tied interface # n"). For
    sa_mc_clip_c only those before the end of the time step at CLIP_UNTIL.

    Usage: python generate_sticky_auglag.py <log> ... (writes REPORTS)."""
    import pathlib
    import re

    out = {}
    for log in logs:
        path = pathlib.Path(log)
        text = path.read_text()
        if path.stem == "sa_mc_clip_c":
            text = text[: text.index(f"converged at time : {CLIP_UNTIL}")]
        found = {}
        for n, change, gap in re.findall(
            r"tied interface # (\d+)\n.*?\n    normal force :\s+(\S+)\s+\S+\n    gap function :\s+(\S+)", text
        ):
            found.setdefault(f"interface {n}", []).append([float(change), float(gap)])
        out[path.stem] = found
    return out


if __name__ == "__main__":
    import json
    import pathlib
    import sys

    target = pathlib.Path(__file__).resolve().parent / REPORTS
    target.write_text(json.dumps(reports(sys.argv[1:])) + "\n")
    print(f"wrote {target}")
