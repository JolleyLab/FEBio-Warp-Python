# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A flat patch sewn by its rim and by a dart, against FEBio.

The cases `sh_two_step_patch_*` of references/small_problems
(generate_patch_constraints.py; docs/design/patch_planning.md, section 6,
X2): small patches of tri3 `elastic-shell`, neo-Hookean, thickness 0.1,
static, two steps. In step 1 the rim is drawn to its target or the dart is
closed; in step 2 a follower pressure loads the patch, the sewing held.

    rim_pin     the midsurface of the rim pinned and moved by `linear
                constraint` boundary conditions, x = -sx + 2 m, the offset on
                a load curve: the edge is free to turn
    rim_clamp   both faces of the rim moved by m (prescribed displacement and
                shell displacement): the edge does not turn
    rim_set     the pin as linear constraint sets, 0.5 x + 0.5 sx = m,
                augmented, rhs constant
    dart_tie    the front faces of the dart tied by `linear constraint`
                boundary conditions with an offset on a load curve that
                closes the gap (parent on side A, front faces only)
    dart_set    the front and the back faces tied by linear constraint sets,
                augmented, rhs constant

Every parent of a `linear constraint` boundary condition in these inputs is
a front-face degree of freedom (x, y, z), shell degrees of freedom only
children: FEBio 4.13.0 does not find a parent sx, sy or sz when it
assembles an `elastic-shell` element (docs/design/constraints.md).

Before them, the basics (stages 1 and 2 of X2):

    offset_constant, offset_curve, offset_set
                the midsurface of one edge of two tri3 shells raised by half a
                thickness: parent z, child sz, offset constant or on a load
                curve; and the same as a linear constraint set; no load
    edge_pin, edge_clamp
                the edge of a 3 x 3 square raised by one thickness, pinned on
                its midsurface or clamped on both faces, then a pressure

What is compared, on FEBio's path: the displacement of every node and the
stress of every element at all 21 states against FEBio 4.13.0's log, the
iteration counts of each step, and for the dart the nodal reaction at the
seam (FEBio's Rx, Ry, Rz). Observed on December 4, 2026, on CPU: 3.7e-12 of
the largest value at most (stages 1 and 2: 2.6e-12), and FEBio's iteration count in every time step.
Tolerances as tests/test_suture_ring.py.

Also held: what each form holds (the midsurface on its target, the gap
closed), that the pin lets the edge turn where the clamp does not, the
back faces of the dart tied by elimination (parent sx, which FEBio 4.13.0
does not run) against FEBio's set form, and that the adjoint refuses the
elimination with a clear error, no gradient written.
"""

import hashlib
import json
import pathlib
import re
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb, read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CUDA = DEVICE.startswith("cuda")
AGAINST_FEBIO = 1e-7 if CUDA else 1e-9
COUNT = 2  # iterations per step against FEBio (tests/test_suture_ring.py)
STEP_1 = 10
THICKNESS = 0.1
# What the elimination holds is written, not solved for. The sets hold it
# to their augmentation tolerance (tol 1e-4 of the multipliers): observed
# 3.0e-5 off the rim's target and 9.8e-6 of gap left.
WRITTEN = 1e-12
AUGMENTED = 1e-4
# FEBio 4.13.0's iterations in each step, from its log of the run that made
# the reference (the reference stores the states, not the counts).
FEBIO_ITERATIONS = {
    "offset_constant": (12, 0),
    "offset_curve": (30, 0),
    "offset_set": (13, 0),
    "edge_pin": (30, 27),
    "edge_clamp": (30, 25),
    "rim_pin": (30, 40),
    "rim_clamp": (30, 30),
    "rim_set": (19, 66),
    "dart_tie": (30, 30),
    "dart_set": (16, 46),
}
# The rim: a disk of 37 nodes in three rings, the 18 of the outer ring the
# rim; its midsurface target (generate_patch_constraints.py, `rim_target`):
# enlarged by 5 %, tilted by 20 degrees about x, lifted by 0.3.
RIM = list(range(20, 38))
SCALE, TILT, LIFT = 1.05, np.radians(20.0), 0.3
# The dart: side A (parents) and side B, pair by pair.
SIDE_A, SIDE_B = [24, 26, 28], [25, 27, 29]

# The stage 1 inputs have one step; the others are sh_two_step_patch_<case>.
FILES = {f"offset_{form}": f"sh_patch_offset_{form}" for form in ("constant", "curve", "set")}
# Stage 1: the midsurface of nodes 2 and 4 (the edge x = 1 of two tri3) raised
# by 0.05. Stage 2: the edge x = 1 of a 3 x 3 square (nodes 4, 8, 12, 16)
# raised by 0.1.
BASIC_EDGE, BASIC_LIFT = [2, 4], 0.05
SQUARE_EDGE, EDGE_LIFT = [4, 8, 12, 16], 0.1

_RUNS = {}


def solved(case):
    """(reference, model, results, states) of one case, run once per module."""
    if case not in _RUNS:
        ref = json.loads((CASES / "febio" / f"{FILES.get(case, f'sh_two_step_patch_{case}')}.json").read_text())
        deck = CASES / ref["input"]
        if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
            raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
        model = read_feb(deck)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        _RUNS[case] = (ref, model, system, results, states)
    return _RUNS[case]


def faces(case, nodes):
    """(u, w, t): the front and back face displacements of `nodes` at every
    state, and the times."""
    _, model, _, results, _ = solved(case)
    index = model.mesh.node_index(nodes)
    u = np.stack([s.displacement[index] for s in results.states])
    w = np.stack([s.shell_displacement[index] for s in results.states])
    return u, w, np.array([s.time for s in results.states])


def rim_target():
    """m: the displacement that takes the midsurface point of each rim node
    to its target, the midsurface THICKNESS / 2 below the node."""
    _, model, *_ = solved("rim_pin")
    X = model.mesh.nodes[model.mesh.node_index(RIM)]
    c = -THICKNESS / 2
    p = SCALE * np.column_stack([X[:, 0], X[:, 1], X[:, 2] - THICKNESS / 2 - c])
    target = np.column_stack(
        [
            p[:, 0],
            p[:, 1] * np.cos(TILT) - p[:, 2] * np.sin(TILT),
            p[:, 1] * np.sin(TILT) + p[:, 2] * np.cos(TILT) + c + LIFT,
        ]
    )
    return target - (X - [0.0, 0.0, THICKNESS / 2])


class _Patch:
    case = ""

    def test_against_febio(self):
        ref, model, _, results, _ = solved(self.case)
        rec = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(rec["values"])
        u = np.stack([s.displacement[model.mesh.node_index(rec["items"])] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), AGAINST_FEBIO)
        srec = next(r for r in ref["records"] if "sx" in r["data"])
        logged = np.array(srec["values"])
        stress = np.stack([s.stress["Patch"] for s in results.states])
        self.assertEqual(stress.shape, logged.shape)
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), AGAINST_FEBIO)
        counts = [s.iterations for s in results.states[1:]]
        febio = FEBIO_ITERATIONS[self.case]
        self.assertLessEqual(abs(sum(counts[:STEP_1]) - febio[0]), COUNT)
        self.assertLessEqual(abs(sum(counts[STEP_1:]) - febio[1]), COUNT)

    def test_coverage(self):
        _, model, *_ = solved(self.case)
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())


class _Basic(_Patch):
    share = None  # the part of the lift asked for at time t

    def test_midsurface_is_raised(self):
        """(z + sz) / 2 at the raised edge: written for the elimination,
        to the augmentation tolerance for the set (observed 4.2e-6)."""
        u, w, t = faces(self.case, BASIC_EDGE)
        tol = AUGMENTED if self.case == "offset_set" else WRITTEN
        mid = 0.5 * (u + w)[..., 2]
        np.testing.assert_allclose(
            mid, np.broadcast_to(BASIC_LIFT * self.share(t)[:, None], mid.shape), rtol=0, atol=tol
        )

    def test_same_as_the_ramp_at_the_end(self):
        """At t = 1 all three forms give the same shells (the constant
        offset and the set reach it from the first time step)."""
        u, _, _ = faces(self.case, [1, 2, 3, 4])
        ramp, _, _ = faces("offset_curve", [1, 2, 3, 4])
        tol = AUGMENTED if self.case == "offset_set" else 1e-12
        np.testing.assert_allclose(u[-1], ramp[-1], rtol=0, atol=tol)


class OffsetConstantTests(_Basic, unittest.TestCase):
    """Stage 1: the offset constant, all of it from the first time step."""

    case = "offset_constant"
    share = staticmethod(lambda t: np.where(t > 0, 1.0, 0.0))


class OffsetCurveTests(_Basic, unittest.TestCase):
    """Stage 1: the offset on a ramp."""

    case = "offset_curve"
    share = staticmethod(lambda t: t)

    def test_adjoint_refuses_the_elimination(self):
        _, _, system, _, states = solved(self.case)
        with self.assertRaisesRegex(NotImplementedError, "not spread to the dependent entries"):
            parameter_gradient(system, states[-1], np.ones((system.n, 3)))
        for name, array in system.parameters().items():
            self.assertFalse(array.grad.numpy().any(), name)


class OffsetSetTests(_Basic, unittest.TestCase):
    """Stage 1: the cross-check in the Constraints section."""

    case = "offset_set"
    share = staticmethod(lambda t: np.where(t > 0, 1.0, 0.0))


class EdgePinTests(_Patch, unittest.TestCase):
    """Stage 2: the edge pinned on its midsurface and raised."""

    case = "edge_pin"

    def test_midsurface_is_on_target(self):
        u, w, t = faces(self.case, SQUARE_EDGE)
        target = np.zeros_like(u)
        target[..., 2] = EDGE_LIFT * np.minimum(t, 1.0)[:, None]
        np.testing.assert_allclose(0.5 * (u + w), target, rtol=0, atol=WRITTEN)

    def test_edge_turns_where_the_clamp_does_not(self):
        """The edge turns by 7.5 to 8.8 degrees in step 1 and 9.6 to 11.2
        under the pressure; clamped it stays at 0. The two squares differ by
        25 % and 32 % of the largest displacement."""
        for case, least in (("edge_pin", 5.0), ("edge_clamp", None)):
            u, w, _ = faces(case, SQUARE_EDGE)
            d = np.array([0.0, 0.0, THICKNESS]) + u - w
            angle = np.degrees(np.arccos(d[..., 2] / np.linalg.norm(d, axis=-1)))
            if least is None:
                np.testing.assert_allclose(angle, 0.0, rtol=0, atol=1e-6)
            else:
                self.assertGreater(angle[STEP_1].min(), least)
                self.assertGreater(angle[-1].min(), angle[STEP_1].min())
        pin, _, _ = faces("edge_pin", list(range(1, 17)))
        clamp, _, _ = faces("edge_clamp", list(range(1, 17)))
        for k in (STEP_1, 2 * STEP_1):
            self.assertGreater(abs(pin[k] - clamp[k]).max() / abs(pin[k]).max(), 0.2)


class EdgeClampTests(_Patch, unittest.TestCase):
    case = "edge_clamp"


class RimPinTests(_Patch, unittest.TestCase):
    case = "rim_pin"

    def test_midsurface_is_on_target(self):
        """(u + w) / 2 = t m over step 1 and m in step 2, at every rim node."""
        u, w, t = faces(self.case, RIM)
        m = rim_target()
        share = np.minimum(t, 1.0)[:, None, None]
        np.testing.assert_allclose(0.5 * (u + w), share * m[None], rtol=0, atol=WRITTEN)
        self.assertGreater(abs(m[:, 2]).max(), 6 * THICKNESS)  # the rim moves by several thicknesses

    def test_edge_turns(self):
        """The director at the rim turns with the tilt in step 1 (20 degrees:
        the step is the tilt with a uniform stretch) and further under the
        pressure; the clamp keeps it."""
        for case, turned in (("rim_pin", True), ("rim_clamp", False)):
            u, w, _ = faces(case, RIM)
            d = np.array([0.0, 0.0, THICKNESS]) + u - w  # front less back face
            angle = np.degrees(np.arccos(d[..., 2] / np.linalg.norm(d, axis=-1)))
            if turned:
                np.testing.assert_allclose(angle[STEP_1], 20.0, rtol=0, atol=1e-6)
                self.assertGreater(angle[-1].max(), 30.0)
            else:
                np.testing.assert_allclose(angle, 0.0, rtol=0, atol=1e-6)

    def test_pin_is_not_the_clamp(self):
        """The two holds give different patches: observed 6.8 % of the largest
        displacement after step 1 and 15 % after step 2."""
        pin, _, _ = faces("rim_pin", list(range(1, 38)))
        clamp, _, _ = faces("rim_clamp", list(range(1, 38)))
        for k, least in ((STEP_1, 0.05), (2 * STEP_1, 0.1)):
            self.assertGreater(abs(pin[k] - clamp[k]).max() / abs(pin[k]).max(), least)

    def test_adjoint_refuses_the_elimination(self):
        """No gradient through a linear constraint boundary condition: a
        clear error, and no gradient left written."""
        _, _, system, _, states = solved(self.case)
        lc = next(term for term in system.terms if term.name == "linear constraints")
        self.assertFalse(lc.adjoint_ready)
        with self.assertRaisesRegex(NotImplementedError, "not spread to the dependent entries"):
            parameter_gradient(system, states[-1], np.ones((system.n, 3)))
        for name, array in system.parameters().items():
            self.assertFalse(array.grad.numpy().any(), name)


class RimClampTests(_Patch, unittest.TestCase):
    case = "rim_clamp"


class RimSetTests(_Patch, unittest.TestCase):
    case = "rim_set"

    def test_midsurface_is_on_target(self):
        """The set asks for the target from the first time step; it holds it
        at the end of step 1 and in step 2 to its augmentation tolerance."""
        u, w, _ = faces(self.case, RIM)
        m = rim_target()
        np.testing.assert_allclose(0.5 * (u + w)[STEP_1:], np.broadcast_to(m, u[STEP_1:].shape), rtol=0, atol=AUGMENTED)

    def test_same_patch_as_the_elimination(self):
        """Where both have reached the target (t = 1 and after), the set and
        the elimination give the same patch to the augmentation tolerance
        (observed 1.2e-5 and 4.6e-5 of the largest displacement)."""
        nodes = list(range(1, 38))
        pin, _, _ = faces("rim_pin", nodes)
        constraint_set, _, _ = faces(self.case, nodes)
        for k in range(STEP_1, 2 * STEP_1 + 1):
            self.assertLess(abs(pin[k] - constraint_set[k]).max() / abs(pin[k]).max(), AUGMENTED)

    def test_adjoint_refuses_the_augmented_set(self):
        _, _, system, _, states = solved(self.case)
        with self.assertRaisesRegex(NotImplementedError, "gradients through this term are not built"):
            parameter_gradient(system, states[-1], np.ones((system.n, 3)))


def gap(case, back=False):
    """Position of side A less that of side B, pair by pair, at every state."""
    _, model, *_ = solved(case)
    ua, wa, t = faces(case, SIDE_A)
    ub, wb, _ = faces(case, SIDE_B)
    XA = model.mesh.nodes[model.mesh.node_index(SIDE_A)]
    XB = model.mesh.nodes[model.mesh.node_index(SIDE_B)]
    return (XA - XB) + ((wa - wb) if back else (ua - ub)), XA - XB, t


class DartTieTests(_Patch, unittest.TestCase):
    case = "dart_tie"

    def test_gap_closes_with_the_offset(self):
        """The front-face gap is (1 - t) of the opening over step 1 and zero
        in step 2; the back faces, not tied, stay apart (a hinge)."""
        left, opening, t = gap(self.case)
        share = 1.0 - np.minimum(t, 1.0)
        np.testing.assert_allclose(left, share[:, None, None] * opening[None], rtol=0, atol=WRITTEN)
        back, _, _ = gap(self.case, back=True)
        self.assertGreater(abs(back[STEP_1:]).max(), 0.05)

    def test_seam_reaction_is_febio_s(self):
        """FEBio's Rx, Ry, Rz at the seam: zero at a parent (it has no
        equation) and, at a child, minus the residual after the parent's
        share has been carried to it (zero in step 1, the pressure's load
        in step 2). Before this was built, the parent showed the seam force
        and the child its own share of it (5.4e-3 against 0)."""
        ref, model, _, results, _ = solved(self.case)
        rec = next(r for r in ref["records"] if "Rx" in r["data"])
        logged = np.array(rec["values"])
        reaction = np.stack([s.reaction_force[model.mesh.node_index(rec["items"])] for s in results.states])
        self.assertEqual(reaction.shape, logged.shape)
        np.testing.assert_allclose(reaction, logged, rtol=0, atol=1e-10)
        self.assertGreater(abs(logged[STEP_1:]).max(), 1e-4)

    def test_seam_carries_force(self):
        """The elements pull side A toward side B: the internal force at the
        parents, which the elimination carries to the children, is not zero
        once the dart is closed (observed 5.4e-3 in y at the middle pair)."""
        _, model, system, _, states = solved(self.case)
        system.set_step(states[STEP_1].step)
        system.update(states[STEP_1])  # the terms' data at the end of step 1
        internal = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        for term in system.terms:
            if term.internal:
                term.residual(states[STEP_1], None, internal)
        entries = system.fields.entries_of("displacement")[model.mesh.node_index(SIDE_A)]
        self.assertGreater(abs(internal.numpy()[entries][:, 1]).max(), 1e-3)


class DartSetTests(_Patch, unittest.TestCase):
    case = "dart_set"

    def test_gap_closes_on_both_faces(self):
        for back in (False, True):
            left, _, _ = gap(self.case, back=back)
            np.testing.assert_allclose(left[STEP_1:], 0.0, rtol=0, atol=AUGMENTED)

    def test_seam_reaction_is_febio_s(self):
        """No parent here: the seam force shows at both sides, equal and
        opposite (observed 3.4e-3 in y at the middle pair)."""
        ref, model, _, results, _ = solved(self.case)
        rec = next(r for r in ref["records"] if "Rx" in r["data"])
        logged = np.array(rec["values"])
        reaction = np.stack([s.reaction_force[model.mesh.node_index(rec["items"])] for s in results.states])
        np.testing.assert_allclose(reaction, logged, rtol=0, atol=1e-10)
        self.assertGreater(abs(logged[STEP_1, :, 1]).max(), 3e-3)

    def test_back_faces_tied_by_elimination(self):
        """The dart's tie with the back faces too, by elimination: a parent
        sx (sy, sz) on side A, which FEBio 4.13.0 does not run (it stops in
        the first time step at the most reformations). FEBio-Warp against
        FEBio's set form where both have closed the dart: observed 4.2e-5 of
        the largest displacement, the set's augmentation tolerance."""
        text = (CASES / "inputs" / "sh_two_step_patch_dart_tie.feb").read_text()
        ties = re.findall(r'\t\t<bc name="tie_[xyz]\d+" type="linear constraint">.*?</bc>', text, flags=re.S)
        self.assertEqual(len(ties), 9)
        back = [re.sub(r"<dof>([xyz])</dof>", r"<dof>s\1</dof>", b).replace('name="tie_', 'name="tie_s') for b in ties]
        model = read_feb_string(text.replace("\t</Boundary>", "\n".join(back) + "\n\t</Boundary>"))
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13))
        ref, *_ = solved(self.case)
        rec = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(rec["values"])
        u = np.stack([s.displacement[model.mesh.node_index(rec["items"])] for s in results.states])
        self.assertLess(abs(u[STEP_1:] - logged[STEP_1:]).max() / abs(logged).max(), AUGMENTED)
        index = model.mesh.node_index(SIDE_A + SIDE_B)
        w = np.stack([s.shell_displacement[index] for s in results.states])
        X = model.mesh.nodes[index]
        opening = X[:3] - X[3:]
        share = 1.0 - np.minimum([s.time for s in results.states], 1.0)
        left = opening + w[:, :3] - w[:, 3:]  # the back faces' gap, pair by pair
        np.testing.assert_allclose(left, share[:, None, None] * opening[None], rtol=0, atol=WRITTEN)


if __name__ == "__main__":
    unittest.main()
