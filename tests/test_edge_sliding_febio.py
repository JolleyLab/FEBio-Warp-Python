# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface sliding contact` read by the penalty form of this
code (contact/edge_sliding.py, handoff AD4, "form A").

FEBio's form of the type (FEEdgeToSurfaceSlidingContact) is not built yet:
with the default edge_sliding="febio" an input with the type is refused, with
a note that names the preset that runs it. With edge_sliding="edge-sliding"
(`--preset febio_warp`) the type runs in the penalty form with FEBio's points
(the nodes of the edge), penalty, side and no wire radius, the closest facet
at every update and a quad4 facet as two triangles (docs/design/deviations.md,
row 14m). The type may be declared in a step.

Against FEBio: references/small_problems, the es_e* cases, E3, E4, E5, E8 and
E9 of handoff AE (generate_edge_sliding.py; FEBio 4.13.0 at e4df3f8, the
build with MKL Pardiso, non-symmetric storage since the beam's stiffness is
not symmetric). The two forms are not one model, so the comparison is of the
difference, not of the digits: displacement of every node in every state,
against the largest displacement of the run, and the contact force (the
reactions at the beam's root and the plate's rim, or the radial reaction of
the tube or the vessel), against its largest value. Measured on CPU,
December 5, 2026; the bounds are about twice that:

    case                                 displacement   contact force   why
    es_e3_beam_on_tri3_plate             5.5e-6         2.1e-6          flat facets: the weights alone
                                                                        (reference against current length)
    es_e3_beam_on_tri3_plate_dynamic     5.9e-6         2.0e-6          the same, dynamic
    es_e4_beam_on_quad4_plate            3.5e-2         2.4e-2          a warped facet as two flat triangles
    es_e4_beam_on_quad4_plate_dynamic    3.5e-2         3.9e-2          the same, dynamic
    es_e5_beam_slid_tol_0p01             2.3e-6         1.8e-5          up to t = 0.85, across facets and
                                                                        the ridge; then FEBio lets the tip
                                                                        go off the plate's edge and this
                                                                        form does not (0.2 and 0.6)
    es_e5_beam_slid_tol_0p3              2.2e-2         6.2e-2          up to t = 0.85: FEBio keeps a node
                                                                        on its facet to 0.3 outside it
    es_e8_ring_released_in_tube          9.8e-4         1.0e-3          the release by a tri3 tube that
                                                                        moves out
    es_e8_ring_released_in_tube_dynamic  1.0e-3         2.4e-3          the same, dynamic
    es_e9_ring_three_steps               4.4e-3         1.5e-3          quad4 facets of the vessel;
                                                                        activation by step, the handover;
                                                                        the tube's force 1/0.9 of FEBio's
                                                                        at the crimp (the weights), 9.8e-4
                                                                        after it
    es_e9_ring_three_steps_dynamic       6.2e-3         1.5e-3          the same, dynamic

FEBio's iteration counts are not compared: the tangents differ.
"""

import contextlib
import hashlib
import io
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.__main__ import main
from febio_warp.analysis.choices import FEBIO_4_13, FEBIO_WARP
from febio_warp.analysis.steps import STEP_CONSTRAINTS, build_system, inspect_model, run
from febio_warp.contact.edge_sliding import FEBIO_TYPE, FORM, NO_EFFECT_SETTINGS, TYPE, EdgeSliding, search_reach
from febio_warp.coverage import IMPLEMENTED, NO_EFFECT, NOT_SUPPORTED
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
#: The run's settings: FEBio 4.13.0's in every area but this one.
SETTINGS = {**FEBIO_4_13, "edge_sliding": FORM}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck), deck


def rows(report, name):
    return [e for e in report.entries if e.febio_name == name]


class CoverageTests(unittest.TestCase):
    def test_refused_by_default_with_the_preset_named(self):
        _, model, _ = load("es_e9_ring_three_steps")
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        refused = rows(report, FEBIO_TYPE)
        # The tube's interface in the model, and one declared in each of steps 2 and 3.
        self.assertEqual(len(refused), 3)
        for entry in refused:
            self.assertEqual(entry.status, NOT_SUPPORTED)
            self.assertIn("--preset febio_warp", entry.note)
            self.assertIn(f'edge_sliding="{FORM}"', entry.note)

    def test_read_with_the_form_and_in_a_step(self):
        self.assertEqual(FEBIO_WARP["edge_sliding"], FORM)
        self.assertIn(FEBIO_TYPE, STEP_CONSTRAINTS)
        self.assertIn(TYPE, STEP_CONSTRAINTS)
        _, model, _ = load("es_e9_ring_three_steps")
        report = inspect_model(model, edge_sliding_form=FORM)
        self.assertTrue(report.runnable, report.table())
        read = rows(report, FEBIO_TYPE)
        self.assertEqual({e.status for e in read}, {IMPLEMENTED})
        self.assertEqual(
            sorted(e.where for e in read), ["ring_on_tube", "step 2: ring_on_vessel", "step 3: ring_on_vessel_2"]
        )
        # The settings that do nothing in this form, each with its reason,
        # for every record that gives them.
        for tag in NO_EFFECT_SETTINGS:
            found = rows(report, f"{FEBIO_TYPE}.{tag}")
            self.assertEqual(len(found), 3, tag)
            self.assertEqual({e.status for e in found}, {NO_EFFECT})

    def test_the_reach_is_the_diagonal_of_the_pair(self):
        """search_radius 0 is no limit in FEBio; the device search takes the
        diagonal of the box of the edge and the surface."""
        _, model, _ = load("es_e3_beam_on_tri3_plate")
        record = next(c for s in model.other_sections if s.tag == "Constraints" for c in s.children)
        # The plate spans 2 x 2 at z = 0 and the beam is 0.05 above it, inside it.
        self.assertAlmostEqual(search_reach(record, model), np.sqrt(8.0 + 0.05**2), places=12)
        note = next(e.note for e in rows(inspect_model(model, edge_sliding_form=FORM), FEBIO_TYPE))
        self.assertIn("the reach is 2.82887", note)

    def test_inspect_on_the_command_line(self):
        _, _, deck = load("es_e3_beam_on_tri3_plate")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["inspect", str(deck)]), 1)
        self.assertIn("--preset febio_warp", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["inspect", "--preset", "febio_warp", str(deck)]), 0)
            self.assertEqual(main(["inspect", "--edge-sliding", FORM, str(deck)]), 0)


class AgainstFebioTests(unittest.TestCase):
    def run_case(self, case):
        ref, model, _ = load(case)
        system = build_system(model, device=DEVICE, **SETTINGS)
        results = run(system)
        u = np.stack([s.displacement for s in results.states])
        logged = np.array(ref["records"][0]["values"])
        self.assertEqual(u.shape, logged.shape)
        times = np.array(ref["records"][0]["times"])
        np.testing.assert_allclose(results.times, times, atol=1e-12)
        return ref, model, system, results, u, logged, times

    def reactions(self, ref, model, results, record, name, radial=False):
        """FEBio's and this code's sum of the reaction on a node set in every
        state: z, or along the radius from the z axis."""
        ids = np.asarray(model.mesh.node_sets[name])
        self.assertEqual(list(ids + 1), list(ref["records"][record]["items"]))
        febio = np.array(ref["records"][record]["values"])
        mine = np.stack([s.reaction_force[ids] for s in results.states])
        if not radial:
            return mine[:, :, 2].sum(axis=1), febio[:, :, 2].sum(axis=1)
        X = np.asarray(model.mesh.nodes)[ids, :2]
        r = X / np.linalg.norm(X, axis=1)[:, None]
        return (mine[:, :, :2] * r).sum(axis=(1, 2)), (febio[:, :, :2] * r).sum(axis=(1, 2))

    def check_plate(self, case, displacement, force, until=None):
        """The beam on a plate, up to time `until` if given, against the
        largest value of the run: the displacement, and the contact force on
        the beam from the reaction at its root and on the plate from the
        reaction at its rim, which counts the contact force at the facet
        nodes held there, as FEBio's does (FEResidualVector::Assemble)."""
        ref, model, _, results, u, logged, times = self.run_case(case)
        keep = np.ones(len(times), bool) if until is None else times <= until + 1e-9
        self.assertLess(np.abs(u - logged)[keep].max() / np.abs(logged).max(), displacement)
        for record, name in ((1, "rim"), (2, "root")):
            mine, febio = self.reactions(ref, model, results, record, name)
            self.assertLess(np.abs(mine - febio)[keep].max() / np.abs(febio).max(), force, name)
        return u, logged, times

    def test_beam_on_a_tri3_plate(self):
        """E3. Flat facets, a beam that lies on them from near its root to its
        free tip: the points, weights and side are FEBio's, and only the
        length of the weights (reference here, current in FEBio) differs."""
        self.check_plate("es_e3_beam_on_tri3_plate", 2e-5, 1e-5)

    def test_beam_on_a_tri3_plate_dynamic(self):
        self.check_plate("es_e3_beam_on_tri3_plate_dynamic", 2e-5, 1e-5)

    def test_beam_on_a_warped_quad4_plate(self):
        """E4. A warped facet is two flat triangles here, a bilinear patch in
        FEBio."""
        self.check_plate("es_e4_beam_on_quad4_plate", 7e-2, 5e-2)

    def test_beam_on_a_warped_quad4_plate_dynamic(self):
        self.check_plate("es_e4_beam_on_quad4_plate_dynamic", 7e-2, 8e-2)

    def test_beam_slid_over_facets_and_a_ridge(self):
        """E5 with search_tol 0.01. Across facet boundaries and over the ridge
        between facets that face apart, the two forms agree as on E3. The tip
        passes the plate's edge at t = 0.875: FEBio finds no facet for it and
        lets it go, while this form keeps it on the closest point of the
        edge, and carries it there (row 14m)."""
        u, logged, times = self.check_plate("es_e5_beam_slid_tol_0p01", 1e-5, 5e-5, until=0.85)
        after = times > 0.875
        self.assertGreater(np.abs(u - logged)[after].max() / np.abs(logged).max(), 0.1)

    def test_search_tol_keeps_a_facet_in_febio(self):
        """E5 with search_tol 0.3: FEBio keeps a node on its facet until it
        is 0.3 outside it in facet coordinates; this form takes the closest
        facet at every update, so search_tol has no effect here."""
        self.check_plate("es_e5_beam_slid_tol_0p3", 5e-2, 1.2e-1, until=0.85)

    def test_the_side_is_the_facet_normal(self):
        """With the facets of the plate of E3 turned over, FEBio lets the beam
        through: its normal points away from the beam, and the one node on
        its back side pushes the plate up by 0.0685 near the root, while the
        free tip ends at -1.081 (FEBio 4.13.0, the build with Pardiso,
        December 5, 2026). flip_secondary 0 of this form is the same side."""
        _, model, _ = load("es_e3_beam_on_tri3_plate")
        surface = model.mesh.surfaces["plate_top"]
        surface.facets[:] = [np.asarray(f)[::-1] for f in surface.facets]
        results = run(build_system(model, device=DEVICE, **SETTINGS))
        final = results.states[-1].displacement
        self.assertAlmostEqual(final[-1, 2], -1.081, delta=1e-3)
        self.assertAlmostEqual(final[:25, 2].max(), 0.0685, delta=1e-4)

    def check_ring(self, case, displacement, force, record, name):
        ref, model, system, results, u, logged, times = self.run_case(case)
        self.assertLess(np.abs(u - logged).max() / np.abs(logged).max(), displacement)
        mine, febio = self.reactions(ref, model, results, record, name, radial=True)
        self.assertLess(np.abs(mine - febio).max() / np.abs(febio).max(), force)
        # Step 1 brings the ring to its crimped radius with no contact; the
        # interface that takes it is declared in step 2.
        crimp = times <= 1 + 1e-9
        self.assertLess(np.abs(febio[crimp]).max(), 1e-10)
        self.assertLess(np.abs(mine[crimp]).max(), 1e-10)
        return ref, model, system, results

    def test_ring_released_in_a_tube(self):
        """E8. The ring passes through the tube's facets in step 1, with no
        interface: one active then would push it in, so the zero reaction
        there is the activation by step. In step 2 the tube moves out and
        the ring follows it."""
        self.check_ring("es_e8_ring_released_in_tube", 2e-3, 2.5e-3, 1, "tube")

    def test_ring_released_in_a_tube_dynamic(self):
        self.check_ring("es_e8_ring_released_in_tube_dynamic", 2.5e-3, 5e-3, 1, "tube")

    def check_three_steps(self, case, displacement, force):
        """E9. The tube's interface in the model acts in every step; the
        vessel's of step 2 and of step 3 each act in their own step."""
        ref, model, system, results = self.check_ring(case, displacement, force, 2, "vessel_outer")
        steps = {t.name: t.steps for t in system.all_terms if isinstance(t, EdgeSliding)}
        self.assertEqual(steps, {"ring_on_tube": None, "ring_on_vessel": (1,), "ring_on_vessel_2": (2,)})
        mine, febio = self.reactions(ref, model, results, 1, "tube", radial=True)
        times = np.asarray(results.times)
        # The tube follows the ring in, in front of it, through step 1:
        # what its nodes report is the stretch of its soft shells alone.
        early = times <= 0.9 + 1e-9
        self.assertLess(np.abs(febio[early]).max(), 1e-3 * np.abs(febio).max())
        self.assertLess(np.abs(mine[early] - febio[early]).max(), 1e-8)
        # At t = 1 the tube is 0.001 inside the ring, both prescribed: the
        # force is the penalty times the weights, of the reference length
        # here and of the current length in FEBio, 0.9 of it on the ring
        # crimped to 0.9 (row 14m).
        end = int(np.argmin(np.abs(times - 1)))
        self.assertAlmostEqual(mine[end] / febio[end], 1 / 0.9, delta=1e-3)
        # Let out, the ring's hoop force sets the contact force.
        out = times > 1 + 1e-9
        self.assertLess(np.abs(mine - febio)[out].max() / np.abs(febio).max(), 2.5e-3)

    def test_ring_in_three_steps(self):
        self.check_three_steps("es_e9_ring_three_steps", 1e-2, 4e-3)

    def test_ring_in_three_steps_dynamic(self):
        self.check_three_steps("es_e9_ring_three_steps_dynamic", 1.5e-2, 4e-3)


if __name__ == "__main__":
    unittest.main()
