"""Small inputs for the pieces around the clip (Handoff AG, piece AG4, December 2026).

One case per piece of AG4 that a FEBio run can check, each a small change to
an input of generate.py or generate_clip.py:

    cp_patch_laugon     bk_contact_potential_patch with `laugon` 1 (AUGLAG's
                        number) on the contact potential (4f): FEBio reads
                        the hidden integer parameter (a word is an error
                        there), runs an augmentation pass per time step, and
                        the interface has no augmentation, so the run is the
                        penalty run (56 iterations both)
    rb_lid_static_dynamic
                        bk_rigid_lid_target (a lid moved in step 1, let go
                        under TARGET loads in step 2, more in step 3) with
                        its steps static, dynamic, dynamic (4b): the
                        velocities FEBio's rigid solver gives a body in a
                        static step, by Newmark, and a dynamic step that
                        starts from them
    rb_lid_dynamic_static
                        its first two steps, dynamic and static, with the
                        TARGET loads of step 2 left out: the x translation
                        and z rotation of the lid are open in a static step
                        after a dynamic one (4b). With the TARGET loads
                        FEBio stops on a negative Jacobian in the first
                        static time step (the loads start from a reaction
                        that holds the inertia of the dynamic step), and
                        this code stops at the same time
"""

from __future__ import annotations

import re


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    from generate import contact_potential_patch

    patch = contact_potential_patch()
    laugon = patch.replace(
        '<contact name="potential" surface_pair="pair" type="contact potential">',
        '<contact name="potential" surface_pair="pair" type="contact potential">\n\t\t\t<laugon>1</laugon>',
    )
    assert laugon != patch
    from generate import rigid_lid

    def analyses(text, kinds):
        parts = text.split("<analysis>STATIC</analysis>")
        assert len(parts) == len(kinds) + 1
        out = parts[0]
        for kind, rest in zip(kinds, parts[1:], strict=True):
            out += f"<analysis>{kind}</analysis>" + rest
        return out

    lid = rigid_lid(release=True)
    dynamic_static = analyses(lid, ["DYNAMIC", "STATIC", "STATIC"])
    dynamic_static = re.sub(r'\t\t<step id="3".*?</step>\n', "", dynamic_static, flags=re.S)
    dynamic_static = re.sub(r'\t\t<rigid_load name="let go [^"]*".*?</rigid_load>\n', "", dynamic_static, flags=re.S)
    assert "<rigid_load" not in dynamic_static and '<step id="3"' not in dynamic_static
    # 4g: static, step 3 left out; in step 2 x and y are open and the
    # rotation about z of step 1 is held, under a follower force along the
    # body's x axis (with the rotation open the block turns the lid back
    # and the force would follow nothing).
    follow = re.sub(r'\t\t<step id="3".*?</step>\n', "", lid, flags=re.S)
    follow = re.sub(r'\t\t<rigid_load name="let go [^"]*".*?</rigid_load>\n', "", follow, flags=re.S)
    follow = follow.replace(
        '\t\t<rigid_bc name="f2" type="rigid_fixed">\n\t\t\t<rb>lid</rb>\n\t\t\t<Rx_dof>0</Rx_dof>\n'
        "\t\t\t<Ry_dof>1</Ry_dof>",
        '\t\t<rigid_bc name="f2" type="rigid_fixed">\n\t\t\t<rb>lid</rb>\n\t\t\t<Rx_dof>0</Rx_dof>\n'
        "\t\t\t<Ry_dof>0</Ry_dof>",
    )
    head, tail = follow.split('<rigid_bc name="f2"', 1)
    follow = head + '<rigid_bc name="f2"' + tail.replace("<Rw_dof>0</Rw_dof>", "<Rw_dof>1</Rw_dof>", 1)
    head, tail = follow.rsplit("\t\t</rigid_bc>\n\t</Rigid>\n\t\t</step>", 1)  # the end of step 2
    follow = head + (
        '\t\t</rigid_bc>\n\t\t<rigid_load name="push" type="rigid_force">\n\t\t\t<rb>lid</rb>\n'
        "\t\t\t<dof>Rx</dof>\n\t\t\t<value>FOLLOW_VALUE</value>\n\t\t\t<load_type>FOLLOW</load_type>\n"
        "\t\t</rigid_load>\n\t</Rigid>\n\t\t</step>"
    ) + tail
    assert follow.count("FOLLOW_VALUE") == 1 and follow.count("<Ry_dof>0</Ry_dof>") == 1
    follow = follow.replace("FOLLOW_VALUE", "-0.02")
    # 4h: the spinning body with initial velocities (rigid_ic), ramped
    # (symmetric stiffness) and from zero (non-symmetric, FEBio's initial
    # accelerations not zero).
    from generate import rigid_spin

    ics = (
        '\t<Rigid>\n\t\t<rigid_ic name="v0" type="initial_rigid_velocity">\n\t\t\t<rb>body</rb>\n'
        "\t\t\t<value>0.2,-0.1,0.3</value>\n\t\t</rigid_ic>\n"
        '\t\t<rigid_ic name="w0" type="initial_rigid_angular_velocity">\n\t\t\t<rb>body</rb>\n'
        "\t\t\t<value>0.5,0.3,-0.4</value>\n\t\t</rigid_ic>\n"
    )
    spin = {}
    for case, from_zero in (("rb_spin_initial", False), ("rb_spin_initial_from_zero", True)):
        text = rigid_spin(from_zero=from_zero)
        assert text.count("\t<Rigid>\n") == 1
        spin[case] = text.replace("\t<Rigid>\n", ics)
    # 4d: sliding-elastic auto_penalty on materials other than neo-Hookean
    # and isotropic elastic: the two blocks of sd_blocks_two_pass (two
    # passes, auto_penalty) of isotropic Lee-Sacks (coupled), with and
    # without tangent_scale, and of Mooney-Rivlin (uncoupled).
    from generate_sliding import sliding_blocks

    blocks = sliding_blocks(two_pass=True)
    neo = '<material id="1" name="m" type="neo-Hookean">\n\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0.3</v>'
    assert blocks.count(neo) == 1
    lee_sacks = (
        '<material id="1" name="m" type="isotropic Lee-Sacks">\n\t\t\t<density>1</density>\n\t\t\t<c0>0.2</c0>'
        "\n\t\t\t<c1>0.05</c1>\n\t\t\t<c2>2</c2>\n\t\t\t<k>2</k>\n\t\t\t<tangent_scale>{}</tangent_scale>"
    )
    mooney = (
        '<material id="1" name="m" type="Mooney-Rivlin">\n\t\t\t<density>1</density>\n\t\t\t<c1>0.2</c1>'
        "\n\t\t\t<c2>0.05</c2>\n\t\t\t<k>2</k>"
    )
    auto = {
        "ap_blocks_lee_sacks": blocks.replace(neo, lee_sacks.format(1)),
        "ap_blocks_lee_sacks_scaled": blocks.replace(neo, lee_sacks.format(2)),
        "ap_blocks_mooney": blocks.replace(neo, mooney),
    }
    tags = ["sliding-elastic", "auto_penalty", "two_pass"]
    return {
        "ap_blocks_lee_sacks": (auto["ap_blocks_lee_sacks"], 2, tags + ["isotropic Lee-Sacks"]),
        "ap_blocks_lee_sacks_scaled": (auto["ap_blocks_lee_sacks_scaled"], 2, tags + ["isotropic Lee-Sacks",
                                                                                    "tangent_scale"]),
        "ap_blocks_mooney": (auto["ap_blocks_mooney"], 2, tags + ["Mooney-Rivlin", "uncoupled"]),
        "rb_spin_initial": (spin["rb_spin_initial"], 1, ["rigid body", "dynamic", "initial_rigid_velocity",
                                                          "initial_rigid_angular_velocity"]),
        "rb_spin_initial_from_zero": (spin["rb_spin_initial_from_zero"], 1, [
            "rigid body", "dynamic", "initial_rigid_velocity", "initial_rigid_angular_velocity",
            "initial accelerations"]),
        "cp_patch_laugon": (laugon, 1, ["contact potential", "laugon"]),
        "rb_lid_static_dynamic": (
            analyses(lid, ["STATIC", "DYNAMIC", "DYNAMIC"]), 2,
            ["rigid body", "unknowns", "TARGET", "STATIC", "DYNAMIC", "several steps"]),
        "rb_lid_dynamic_static": (
            dynamic_static, 2,
            ["rigid body", "unknowns", "TARGET", "STATIC", "DYNAMIC", "several steps"]),
        "rb_lid_follow": (
            follow, 2, ["rigid body", "unknowns", "rigid_force FOLLOW", "several steps"]),
    }  # fmt: skip
