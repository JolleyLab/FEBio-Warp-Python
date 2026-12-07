"""The outputs of the clip on three small inputs (Handoff AG, piece AG1, December 2026).

Kept apart from generate_clip.py: these are inputs of that file with another
Output section, which asks for what a clip run is read by, as FEBio writes
it:

    plot file   the rigid body variables (rigid position, angular position,
                rotation vector, Euler angle, velocity, acceleration, angular
                velocity and acceleration, rigid force and torque), and the
                contact traction and pressure where the input has contact
    log         rigid_body_data of every rigid body, with all of its names,
                and rigid_connector_data of every connector

The cases:

    ou_rigid_lock          rl_lock_auglag: two rigid bodies with unknowns,
                           static, joined by a rigid lock from the second
                           step (the connector logs zeros before it is on)
    ou_strip_moved_block   cp_strip_moved_block: one rigid body that the
                           input moves, static, against a shell strip under
                           a contact potential (the reaction on a moved
                           body; the contact traction of the potential)
    ou_clip_a              mc_clip_a: the mini clip, dynamic, three rigid
                           bodies and two revolute joints, a contact
                           potential (velocities and accelerations from the
                           dynamic step)

Their plot files and log data files are kept (make_references.py, KEEP_FILES).
"""

from __future__ import annotations

import re

from generate_clip import LOCK_FORMS, mini_clip, rigid_lock, strip_moved_block

RIGID_BODY_NAMES = (
    "x;y;z;qx;qy;qz;qw;thx;thy;thz;Fx;Fy;Fz;Mx;My;Mz;vx;vy;vz;ax;ay;az;"
    "omx;omy;omz;alx;aly;alz;R11;R12;R13;R21;R22;R23;R31;R32;R33;EulerX;EulerY;EulerZ"
)
CONNECTOR_NAMES = "RCFx;RCFy;RCFz;RCMx;RCMy;RCMz;RCx;RCy;RCz;RCthx;RCthy;RCthz"
RIGID_PLOT = (
    "displacement",
    "rigid position",
    "rigid angular position",
    "rigid rotation vector",
    "Euler angle",
    "rigid velocity",
    "rigid acceleration",
    "rigid angular velocity",
    "rigid angular acceleration",
    "rigid force",
    "rigid torque",
)
CONTACT_PLOT = ("contact traction", "contact pressure")


def with_outputs(text: str, stem: str, bodies: str, connectors: str | None, contact: bool) -> str:
    """The input with its Output section replaced by the clip outputs."""
    plot = RIGID_PLOT + (CONTACT_PLOT if contact else ())
    out = ["\t<Output>", '\t\t<plotfile type="febio">']
    out += [f'\t\t\t<var type="{v}"/>' for v in plot]
    out += ["\t\t</plotfile>", "\t\t<logfile>"]
    out.append(f'\t\t\t<rigid_body_data data="{RIGID_BODY_NAMES}" file="{stem}_rigid.txt">{bodies}</rigid_body_data>')
    if connectors:
        out.append(
            f'\t\t\t<rigid_connector_data data="{CONNECTOR_NAMES}" file="{stem}_connectors.txt">'
            f"{connectors}</rigid_connector_data>"
        )
    out += ["\t\t</logfile>", "\t</Output>"]
    text, n = re.subn(r"\t<Output>.*?</Output>", "\n".join(out), text, flags=re.S)
    assert n == 1, "the input has one Output section"
    return text


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["rigid_body_data", "rigid outputs"]
    return {
        "ou_rigid_lock": (
            with_outputs(rigid_lock(*LOCK_FORMS["rl_lock_auglag"]), "ou_rigid_lock", "2,3", "1", contact=False),
            2,
            tags + ["rigid_connector_data", "rigid lock"],
        ),
        "ou_strip_moved_block": (
            with_outputs(strip_moved_block(), "ou_strip_moved_block", "2", None, contact=True),
            2,
            tags + ["contact traction", "contact potential", "rigid_displacement", "rigid_rotation"],
        ),
        "ou_clip_a": (
            with_outputs(mini_clip("a"), "ou_clip_a", "2,3,4", "1,2", contact=True),
            2,
            tags + ["rigid_connector_data", "contact traction", "contact potential", "rigid revolute joint",
                    "dynamic"],  # fmt: skip
        ),
    }
