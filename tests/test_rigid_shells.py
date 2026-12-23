# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies made of shell elements (Handoff AG, piece AG3).

FEBio reads a shell part of a rigid material as a `rigid-shell` domain
(FERigidShellDomain): no shell unknowns at its nodes, and a mass, center of
mass and inertia from the shell area, its thickness and the density
(CalculateMass, CalculateCOM, CalculateMOI, summed by FERigidBody). Its
Jacobian has no factor 1/2 for the thickness coordinate, so the mass is
twice the area times the thickness times the density: the block of
`rs_strip_moved_shell`, a 3 x 3 x 1 box of area 30 with thickness 1 and
density 1, has mass 60 in FEBio's log (followed here).

The cases are inputs of generate_clip.py with a rigid hex8 part replaced by
the tri3 shell of its outer surface (generate_rigid_shells.py), each against
FEBio develop a2a2bdac (`febio_dev/`):

    rs_strip_moved_shell    a shell body that the input moves and turns,
                            against a strip under a contact potential
    rs_strip_joined_shell   a shell body with unknowns, turned by a
                            revolute joint
    rs_strip_joined_mixed   one body of a hex8 part and a tri3 shell part
    rs_clip_a ... rs_clip_d the mini clip with tri3 shell arms through its
                            four stages: dynamic, the contact potential on
                            an arm, sticky grasps with the arm surfaces as
                            primary, the release with locks and TARGET loads

Measured December 6, 2026, on CPU and a Quadro RTX 8000: FEBio's iterations
in every case (the totals below), the logged displacement and stress within
2e-11 of the largest value on the strip cases and stage a, and within 6e-7
(stage b, the stress), 4e-8 and 4e-9 on stages b to d. The mass, center and
inertia of every body agree with FEBio's log to the six digits it prints.
On a GPU round-off grows in the release of stage d, from one run to the next
to between 0.02 and 1.18 of its tolerance, so there it runs with both
deterministic modes (support.deterministic_on_gpu).
"""

import json
import pathlib
import unittest

import numpy as np
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    comprehensive_tier,
    deterministic_on_gpu,
    setUpModule,
    tearDownModule,
)

#: The tier of stage d: quick on CPU, higher on a GPU, where it runs in a process of its own.
STAGE_D = (
    comprehensive_tier(
        "the mini clip with shell arms through its release, in a process of its own; about 20 s on a GPU"
    )
    if DEVICE.startswith("cuda")
    else lambda test: test
)

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

#: FEBio develop's total of equilibrium iterations, and the tolerance on the
#: logged values, as a fraction of the largest value of a record.
FEBIO = {
    "rs_strip_moved_shell": (162, 1e-10),
    "rs_strip_joined_shell": (165, 1e-10),
    "rs_strip_joined_mixed": (165, 1e-10),
    "rs_clip_a": (102, 1e-10),
    "rs_clip_b": (254, 5e-6),
    "rs_clip_c": (455, 5e-7),
    "rs_clip_d": (508, 5e-8),
}

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def model_of(case):
    from febio_warp.io import read_feb

    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"]), ref


class MassProperties(unittest.TestCase):
    """The body of a rigid shell part against the values FEBio logs when it starts."""

    def properties(self, case, name):
        from febio_warp.constraints.rigid_parts import mass_properties

        model, _ = model_of(case)
        declared = model.material(name).value("center_of_mass")
        return mass_properties(model, name, None if declared is None else np.asarray(declared, float).ravel())[:3]

    def test_shell_box(self):
        # FEBio: mass 60, center 7, 1, -1.3 (declared), inertia diag(74, 74, 126).
        mass, center, inertia = self.properties("rs_strip_moved_shell", "block")
        self.assertAlmostEqual(mass, 60.0, places=12)
        np.testing.assert_allclose(center, [7.0, 1.0, -1.3], atol=1e-14)
        np.testing.assert_allclose(inertia, np.diag([74.0, 74.0, 126.0]), atol=1e-11)

    def test_solid_and_shell_parts(self):
        # FEBio: the hex8 block (volume 9) and its shell (60), mass 69.
        mass, _, _ = self.properties("rs_strip_joined_mixed", "block")
        self.assertAlmostEqual(mass, 69.0, places=12)

    def test_clip_arm(self):
        # FEBio: mass 1.136e-06, Ixx -5.59067e-06, Ixz 1.2496e-06 about the
        # declared center (-1, -0.4, -3), the arm's lower end.
        mass, center, inertia = self.properties("rs_clip_a", "Clip-Posterior")
        self.assertAlmostEqual(mass / 1.136e-06, 1.0, places=12)
        self.assertAlmostEqual(inertia[0, 0] / -5.59067e-06, 1.0, places=5)
        self.assertAlmostEqual(inertia[0, 2] / 1.2496e-06, 1.0, places=4)

    def test_no_shell_unknowns(self):
        from febio_warp.discretization.fields import build_field_table

        model, _ = model_of("rs_strip_joined_shell")
        table = build_field_table(model)
        block = model.mesh.block("Block")
        self.assertTrue((table.entry[np.unique(block.connectivity), 1] < 0).all())


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AgainstFEBio(unittest.TestCase):
    def compare(self, case):
        from febio_warp.analysis.choices import FEBIO as FEBIO_CHOICES
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.output.logdata import log_records, record_values

        model, ref = model_of(case)
        results = run(build_system(model, device=DEVICE, **FEBIO_CHOICES))
        iterations, tolerance = FEBIO[case]
        self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, ref["records"], strict=True):
            with self.subTest(record=";".join(r.names)):
                at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
                np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
                mine = np.array([record_values(model, r, results.states[k]) for k in at])
                logged = np.array(theirs["values"])
                self.assertLessEqual(abs(mine - logged).max(), tolerance * abs(logged).max())

    def test_moved_shell(self):
        self.compare("rs_strip_moved_shell")

    def test_joined_shell(self):
        self.compare("rs_strip_joined_shell")

    def test_mixed_body(self):
        self.compare("rs_strip_joined_mixed")

    def test_clip_a(self):
        self.compare("rs_clip_a")

    def test_clip_b(self):
        self.compare("rs_clip_b")

    def test_clip_c(self):
        self.compare("rs_clip_c")

    @STAGE_D
    @deterministic_on_gpu
    def test_clip_d(self):
        self.compare("rs_clip_d")


if __name__ == "__main__":
    unittest.main()
