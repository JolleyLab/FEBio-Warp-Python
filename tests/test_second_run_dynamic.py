# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A second run of one system whose first step is dynamic equals the first.

A run from the start returns every term to how it was built
(docs/design/restart.md, section 4). In a dynamic first step the initial
accelerations, M a = F at time zero, are solved from what the terms hold,
so the terms are returned before that solve.

The reference is the first run of the same system, which is the run of a new
one. On the CPU the two are equal to the last digit; the tolerance leaves
room for round-off on a GPU. In parentheses, the largest difference in
displacement when the terms still hold the end of the first run:

    rb_spin_initial           a free rigid body with initial velocities: its
                              rotation, spin and momentum (1.6e-4)
    rn_release_free_dynamic   a deformable block on a rigid body (2.6e-5)
    bk_linear_constraint_set  made dynamic: the multipliers of an augmented
                              linear constraint (1.4e-2)
    st_block_on_slab          made dynamic, with a constant penalty: the
                              attachments of sticky contact (0.45)
    sd_blocks_friction        made dynamic, the blocks overlapping by 0.14 at
                              time zero: the anchors of friction (1.4e-2)
"""

import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"

#: Of the largest value over the run, for u, v and a.
SAME = 1e-9


def dynamic(model):
    for step in model.steps:
        step.control.set("analysis", "DYNAMIC")


def constant_penalty(model):
    dynamic(model)
    (interface,) = [c for c in model.contact if c.type == "sticky"]
    interface.child("penalty").attrs.pop("lc")


def in_touch(model):
    dynamic(model)
    model.mesh.nodes[np.unique(model.mesh.block("Upper").connectivity), 2] -= 0.2


class SecondRun(unittest.TestCase):
    def check(self, case, edit=None):
        model = read_feb(INPUTS / f"{case}.feb")
        if edit is not None:
            edit(model)
        system = build_system(model, device=DEVICE, **FEBIO)
        first, second = (run(system, keep_states=True)[1] for _ in range(2))
        self.assertEqual([s.time for s in first], [s.time for s in second])
        u, v, a = (
            [np.array([getattr(s, name).numpy() for s in states]) for states in (first, second)]
            for name in ("u", "v", "a")
        )
        # The initial accelerations first: a difference starts there.
        self.assertLessEqual(np.abs(a[0][0] - a[1][0]).max(), SAME * np.abs(a[0]).max(), "the initial accelerations")
        for name, (one, two) in (("u", u), ("v", v), ("a", a)):
            self.assertLessEqual(np.abs(one - two).max(), SAME * np.abs(one).max(), name)

    def test_rigid_body_with_initial_velocities(self):
        self.check("rb_spin_initial")

    def test_rigid_body_and_a_deformable_block(self):
        self.check("rn_release_free_dynamic")

    def test_multipliers_of_a_linear_constraint(self):
        self.check("bk_linear_constraint_set", dynamic)

    def test_attachments_of_sticky_contact(self):
        self.check("st_block_on_slab", constant_penalty)

    def test_anchors_of_friction(self):
        self.check("sd_blocks_friction", in_touch)


if __name__ == "__main__":
    unittest.main()
