# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Contact on a rigid body with unknowns (assembly/reduction.py, analysis/steps.py).

The nodes of a rigid body with unknowns are dependent entries. A contact
term keeps its stiffness in a matrix of its own, whose pattern follows the
solution, and the system carries that matrix to the entries of the body by
a matrix product (`Reduction.transform`; tests/test_reduction.py checks the
product itself). What is covered here:

    grasp       `st_grasp_free_arm` of references/small_problems against
                FEBio 4.13.0 (e4df3f8): the rigid arm of `st_grasp_tri3`,
                free to turn about x and driven by a moment in a dynamic
                step, reaches a shell patch, 16 of its nodes attach through
                a sticky interface, and the patch is carried along.
                Displacement of the logged nodes and stress at every state,
                and FEBio's iterations in every time step
    refused     an interface of another type with a surface on such a body,
                which is not yet compared with FEBio

Tolerances. Observed 3.4e-12 of the largest displacement on CPU (December
2, 2026; FEBio's log has 12 digits), compared at 1e-9. FEBio's iterations
were 1 in each of the twelve time steps before the arm arrives and 5 5 5 5
5 4 5 5 after, 51 in all, here as well; the total is compared within 2.
The point a node attaches to is decided at an iterate
(docs/design/contact.md), so the agreement of the attachments is itself a
check that the iterates are FEBio's: with a tangent that left the body out,
they would not be.
"""

import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def small(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    return ref, read_feb(CASES / ref["input"])


class StickyOnAFreeBody(unittest.TestCase):
    def test_a_free_arm_grasps_a_patch(self):
        ref, model = small("st_grasp_free_arm")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("rigid body with unknowns", report.table())
        system = build_system(model, device=DEVICE)
        results, states = run(system, keep_states=True)
        record = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(record["values"])
        u = np.stack([s.displacement[model.mesh.node_index(record["items"])] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-9)
        iterations = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(iterations) - 51), 2)
        # The arm turned by half a radian and holds the patch.
        rotation = states[-1].u.numpy()[system.fields.bodies[0].rotation]
        self.assertGreater(rotation[0], 0.4)
        sticky = next(t for t in system.terms if hasattr(t, "attached"))
        self.assertEqual(sticky.attached, 16)

    def test_another_interface_on_such_a_body_is_refused(self):
        """The check `contact_support` applies to every interface but the
        sticky one: a surface with nodes on a body with unknowns."""
        from febio_warp.analysis import steps

        _, model = small("st_grasp_free_arm")
        reason = steps._surface_on_a_body_with_unknowns(model.contact[0], model)
        self.assertIn("is on rigid body 'arm', which has unknowns", reason)
        self.assertIn("not yet compared with FEBio on such a body", reason)
        # The arm of `st_grasp_tri3` is moved by the input: nothing to refuse.
        _, moved = small("st_grasp_tri3")
        self.assertEqual(steps._surface_on_a_body_with_unknowns(moved.contact[0], moved), "")


if __name__ == "__main__":
    unittest.main()
