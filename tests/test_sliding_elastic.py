"""Sliding-elastic contact with tension against a fixed rigid surface
(contact/sliding_elastic.py), and fixed rigid parts (constraints/rigid_parts.py).

What is covered:

    rigid       a "rigid body" part held by "rigid_fixed" in all six
                components is geometry: its nodes are fixed, it has no shell
                displacement and no term of its own; a body that can move
                is refused
    force       against an independent NumPy evaluation of FEBio's formulas
                (integration points, ray projection, gap, traction, nodal
                forces with the current area)
    tangent     against central differences of the residual with the facets
                held; it is not symmetric
    FEBio       `se_patch_to_target` of references/small_problems against
                FEBio 4.13.0 (source build at e4df3f8): displacement of the
                49 leaflet nodes, stress of the 36 elements, and "contact
                gap" and "contact pressure" of the 36 facets
    search      candidates from a wp.Mesh of the target choose the same
                facets as trying every facet
    quad4       `se_patch_to_quad_target`: the target as bilinear quad4 facets
    flips       `se_patch_to_target_flipped`, the same input with flip_primary
                and flip_secondary set, against its own FEBio result
    gradient    the adjoint gradient of an output with respect to the
                penalty against central differences
    coverage    the report, and what is refused

Measured, CPU and CUDA, both cases: displacement to 8e-11, stress to 4e-10,
gap to 7e-13 and pressure to 4e-11 (absolute, of 0.67 and 20). 45 iterations
against FEBio's 55; the tangent here is the exact derivative, not FEBio's
stiffness, so the counts are not expected to match.

A point learned on the way: where an integration point projects onto an edge
shared by two target triangles, both are valid and round-off chooses, in
FEBio as here, and the facet once chosen is kept while the ray still meets
it. A first version of the reference had such points; CPU and CUDA then
differed by 2e-6 and FEBio's flipped and unflipped runs by 2e-5. The target
grid of the reference is placed to avoid it.
"""

import copy
import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints.rigid import FixedRigidPart, fixed_rigid_materials, fixed_rigid_nodes
from febio_warp.contact.sliding_elastic import SlidingElastic
from febio_warp.discretization.fields import FIXED, build_field_table
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "se_patch_to_target"


def load(case=CASE):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def interface(system) -> SlidingElastic:
    return next(t for t in system.terms if isinstance(t, SlidingElastic))


def contact(model):
    return model.contact[0]


def bulged_state(system, model, time=0.6, seed=5):
    """The leaflet lifted toward the target and perturbed, target untouched."""
    rng = np.random.default_rng(seed)
    entry = system.fields.entries_of("displacement")
    leaflet = entry[np.unique(model.mesh.block("Leaflet").connectivity)]
    u = np.zeros((system.n, 3))
    xy = model.mesh.nodes[np.unique(model.mesh.block("Leaflet").connectivity), :2]
    u[leaflet, 2] = 0.4 * np.sin(np.pi * xy[:, 0] / 10) * np.sin(np.pi * xy[:, 1] / 10)
    u[leaflet] += 0.05 * rng.standard_normal((len(leaflet), 3))
    state = system.state()
    state.time = time
    state.u.assign(u)
    return state, u


def term_residual(system, term, u, time=0.6):
    """The term's residual at u with the facets of the last update held."""
    state = system.state()
    state.time = time
    state.u.assign(u)
    out = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
    term.residual(state, None, out)
    return out.numpy()


class FixedRigidPartTests(unittest.TestCase):
    def test_a_fixed_rigid_part_is_geometry(self):
        _, model = load()
        self.assertEqual(fixed_rigid_materials(model), {"target"})
        nodes = fixed_rigid_nodes(model)
        np.testing.assert_array_equal(nodes, np.unique(model.mesh.block("Target").connectivity))
        table = build_field_table(model)
        self.assertTrue((table.bc[table.entries_of("displacement", nodes)] == FIXED).all())
        # No shell displacement for the target, though it is written as a shell part.
        self.assertTrue((table.entries_of("shell displacement", nodes) == -1).all())
        self.assertTrue((table.entries_of("shell displacement", np.arange(49)) >= 0).all())
        system = build_system(model, device=DEVICE)
        part = next(t for t in system.terms if isinstance(t, FixedRigidPart))
        self.assertEqual((part.name, part.block_count), ("Target", 0))

    def test_a_body_that_can_move_is_refused(self):
        _, model = load()
        rigid = next(s for s in model.other_sections if s.tag == "Rigid")
        rigid.children[0].set("Rz_dof", 0)
        self.assertEqual(fixed_rigid_materials(model), set())
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("a rigid body that can move", report.table())


class ForceAndTangentTests(unittest.TestCase):
    TARGET = CASE

    def setUp(self):
        _, self.model = load(self.TARGET)
        self.system = build_system(self.model, device=DEVICE)
        self.term = interface(self.system)
        self.state, self.u = bulged_state(self.system, self.model)
        self.term.update(self.state)

    def test_force_matches_the_formulas_of_febio(self):
        model, u = self.model, self.u
        entry = self.system.fields.entries_of("displacement")
        x = model.mesh.nodes + u[entry]
        eps = 30.0 * 0.6
        g = 1.0 / np.sqrt(3.0)
        corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        triangles = [x[t] for t in model.mesh.surfaces["target"].facets]
        want = np.zeros_like(x)
        gaps = []
        for facet in model.mesh.surfaces["leaflet"].facets:
            xe = x[facet]
            for xi, eta in g * corner:  # FE_QUAD4G4, weights 1
                H = 0.25 * (1 + xi * corner[:, 0]) * (1 + eta * corner[:, 1])
                Gr = 0.25 * corner[:, 0] * (1 + eta * corner[:, 1])
                Gs = 0.25 * corner[:, 1] * (1 + xi * corner[:, 0])
                r, a = H @ xe, np.cross(Gr @ xe, Gs @ xe)
                J = np.linalg.norm(a)
                nu = a / J
                best = None
                for y in triangles:  # FENormalProjection::Project with IntersectTri
                    e0, e1 = y[1] - y[0], y[2] - y[0]
                    m = np.cross(e0, e1)
                    m /= np.linalg.norm(m)
                    d = nu @ m
                    if d >= 0:
                        continue
                    ray = m @ (y[0] - r) / d
                    q = r + ray * nu
                    rs = np.linalg.solve(
                        np.array([[e0 @ e0, e0 @ e1], [e0 @ e1, e1 @ e1]]), [e0 @ (q - y[0]), e1 @ (q - y[0])]
                    )
                    if (
                        rs[0] >= -0.01
                        and rs[1] >= -0.01
                        and rs.sum() <= 1.01
                        and -5 < ray
                        and (best is None or ray < best[0])
                    ):
                        best = (ray, q)
                self.assertIsNotNone(best)
                gap = nu @ (r - best[1])
                gaps.append(gap)
                traction = -eps * gap * nu  # ContactTraction with tension, no friction
                want[facet] += np.outer(H, traction * J)  # LoadVector
        got = term_residual(self.system, self.term, u)[entry]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * abs(want).max())
        np.testing.assert_allclose(self.term.gap.numpy(), gaps, rtol=0, atol=1e-13)
        self.assertLess(max(gaps), 0.0)  # the target lies ahead of every point: all in tension
        # Nothing is applied to the target, which is fixed.
        self.assertEqual(abs(got[fixed_rigid_nodes(model)]).max(), 0.0)

    def test_tangent_is_the_derivative_of_the_force(self):
        self.system.update(self.state)
        self.term.linearize(self.state, None)
        rows, cols, vals = self.term.rows.numpy(), self.term.cols.numpy(), self.term.vals.numpy()
        K = np.zeros((3 * self.system.n, 3 * self.system.n))
        for r, c, v in zip(rows, cols, vals):
            K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
        h = 1e-6
        rng = np.random.default_rng(1)
        entry = self.system.fields.entries_of("displacement")
        leaflet = entry[np.unique(self.model.mesh.block("Leaflet").connectivity)]
        for _ in range(6):
            du = np.zeros_like(self.u)
            du[leaflet] = rng.standard_normal((len(leaflet), 3))
            fd = (
                term_residual(self.system, self.term, self.u + h * du)
                - term_residual(self.system, self.term, self.u - h * du)
            ) / (2 * h)
            np.testing.assert_allclose(-(K @ du.ravel()), fd.ravel(), rtol=0, atol=2e-8 * abs(fd).max())
        # The force is not the gradient of an energy: the tangent is not symmetric.
        self.assertGreater(abs(K - K.T).max(), 1e-3 * abs(K).max())


class SearchTests(unittest.TestCase):
    def test_the_hierarchy_chooses_the_facets_the_full_loop_chooses(self):
        # Candidates from Warp's bounding volume hierarchy of the target
        # against every facet tried: the same facet and the same facet
        # coordinates at every integration point, for triangles and quads,
        # with either orientation, at states with large random moves. The
        # facet is the same one; its coordinates agree to round-off, since
        # the two searches are two compiled kernels. Measured on CUDA with
        # Warp 1.20.0: 12 of 3456 coordinates differ, by 2.1e-15 at most
        # (none on CPU, and none on either device with Warp 1.19.0).
        for case in (CASE, CASE + "_flipped", "se_patch_to_quad_target"):
            _, model = load(case)
            system = build_system(model, device=DEVICE)
            term = interface(system)
            for seed in range(4):
                state, _ = bulged_state(system, model, seed=seed)
                found = {}
                for search in ("all", "bvh"):
                    term.search = search
                    term.hit.fill_(-1)  # forget the facets, so that every point is searched
                    term.update(state)
                    found[search] = (term.hit.numpy().copy(), term.where.numpy().copy())
                self.assertTrue((found["all"][0] >= 0).all(), case)
                np.testing.assert_array_equal(found["bvh"][0], found["all"][0], err_msg=case)
                np.testing.assert_allclose(found["bvh"][1], found["all"][1], rtol=0, atol=1e-12, err_msg=case)


class QuadTargetTangentTests(ForceAndTangentTests):
    """The tangent against a target of bilinear quad4 facets, where the
    normal of the target varies over a facet."""

    TARGET = "se_patch_to_quad_target"

    def test_force_matches_the_formulas_of_febio(self):
        self.skipTest("the NumPy check is written for triangles; the quad4 force is checked against FEBio's run")


class FebioAgreementTests(unittest.TestCase):
    def run_case(self, model):
        system = build_system(model, device=DEVICE)
        return system, run(system)

    def compare(self, case):
        ref, model = load(case)
        system, results = self.run_case(model)
        items, logged, _ = record(ref, "ux")
        nodes = model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertGreater(abs(logged).max(), 1.0)  # the patch moves by more than a millimetre
        self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-8)
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Leaflet"] for s in results.states])
        self.assertLess(abs(stress - logged[:, : stress.shape[1]]).max() / abs(logged).max(), 1e-8)
        # FEBio's surface variables at the end time: the mean over each facet's points.
        _, logged, names = record(ref, "contact gap")
        out = interface(system).results()
        for name in ("contact gap", "contact pressure"):
            want = logged[-1][:, names.index(name)]
            np.testing.assert_allclose(out[name], want, rtol=0, atol=1e-8 * abs(want).max())
        self.assertEqual(out["active points"], 4 * 36)
        self.assertLess(abs(out["contact gap"]).max(), 0.7)
        return results

    def test_patch_drawn_onto_a_rigid_target(self):
        self.compare(CASE)

    def test_quad4_target(self):
        # The same surface as 100 bilinear quad4 facets (IntersectQuad).
        self.compare("se_patch_to_quad_target")

    def test_with_both_surfaces_flipped(self):
        # The public FINESSE inputs set flip_primary and flip_secondary. The
        # ray then runs the other way and the gap changes sign, so of several
        # facets on the ray the other end is chosen. On this case the choice
        # is the same and so is the result; FEBio's two runs agree likewise.
        flipped = self.compare(CASE + "_flipped")
        _, model = load()
        _, results = self.run_case(model)
        a, b = results.states[-1].displacement, flipped.states[-1].displacement
        self.assertLess(abs(a - b).max(), 1e-9 * abs(a).max())


class GradientTests(unittest.TestCase):
    def test_gradient_with_respect_to_the_penalty(self):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load()
        solver = model.steps[0].control.child("solver")
        solver.set("dtol", 1e-11)
        solver.set("etol", 1e-20)
        system = build_system(model, device=DEVICE)
        entry = system.fields.entries_of("displacement")
        leaflet = entry[np.unique(model.mesh.block("Leaflet").connectivity)]

        def output(u):
            # The mean height of the leaflet: how far it has been drawn up.
            dJ = np.zeros_like(u)
            dJ[leaflet, 2] = 1.0 / len(leaflet)
            return float(u[leaflet, 2].mean()), dJ

        rows = [r for r in check_parameter_gradients(system, output, rel_step=1e-4) if r.parameter.endswith(".penalty")]
        self.assertEqual(len(rows), 1)
        self.assertGreater(abs(rows[0].adjoint), 1e-4)
        self.assertLess(rows[0].relative_error, 1e-6, msg=f"{rows[0].adjoint} against {rows[0].finite_difference}")


class ReleaseBeyondSearchRadiusTests(unittest.TestCase):
    """deviations.md, row 8t. FEBio's ProjectSurface releases a point whose
    gap exceeds `search_radius` in both forms; here only the augmented form
    does, and the penalty form keeps the point on its kept facet."""

    def projections(self, augmented):
        _, model = load()
        contact(model).set("search_radius", 1.0)
        if augmented:
            contact(model).set("laugon", 1)
            contact(model).set("tolerance", 0.1)
        system = build_system(model, device=DEVICE)
        term = interface(system)
        state, u = bulged_state(system, model)
        term.update(state)
        before = term.hit.numpy().copy()
        # The leaflet lifted through the target, past the search radius.
        entry = system.fields.entries_of("displacement")
        u[entry[np.unique(model.mesh.block("Leaflet").connectivity)], 2] += 2.5
        state.u.assign(u)
        term.update(state)
        return before, term.hit.numpy()

    def test_the_penalty_form_keeps_and_the_augmented_form_releases(self):
        before, penalty = self.projections(False)
        _, augmented = self.projections(True)
        kept = (penalty >= 0) & (penalty == before)
        self.assertGreater(kept.sum(), 0)
        self.assertTrue((augmented[kept] == -1).all())


class CoverageTests(unittest.TestCase):
    def test_report(self):
        _, model = load()
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        table = report.table()
        self.assertIn("penalty with tension against a fixed rigid surface", table)
        self.assertIn("fixed rigid body: geometry only", table)
        self.assertIn("the body is fixed in all six components", table)

    def test_refused(self):
        for tag, value, text in (
            ("tension", 0, "tension = 0"),
            ("fric_coeff", 0.1, "fric_coeff"),
            ("two_pass", 1, "two_pass"),
            # AUGLAG is read (tests/test_sliding_elastic_auglag.py).
            ("laugon", "2", "laugon '2'"),
        ):
            _, model = load()
            contact(model).set(tag, value)
            report = inspect_model(model)
            self.assertFalse(report.runnable, tag)
            self.assertIn(text, report.table())

    def test_a_deformable_secondary_surface_is_read_by_the_pair_term(self):
        """A secondary surface that is not a fixed rigid body is read by
        contact/sliding_pair.py (tests/test_sliding_pair.py); the term of
        this file keeps the fixed rigid target."""
        _, model = load()
        pair = next(r for r in model.mesh.other if r.tag == "SurfacePair")
        changed = copy.deepcopy(model)
        next(r for r in changed.mesh.other if r.tag == "SurfacePair").set("secondary", str(pair.get("primary")))
        row = next(e for e in inspect_model(changed).entries if e.febio_name == "sliding-elastic")
        self.assertIn("between two surfaces that move", row.note)
        row = next(e for e in inspect_model(model).entries if e.febio_name == "sliding-elastic")
        self.assertIn("against a fixed rigid surface", row.note)


if __name__ == "__main__":
    unittest.main()
