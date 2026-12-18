"""Shape enforcement by augmented Lagrangian (handoff AM, part AM2), against FEBio.

FEBio's `sliding-elastic` with `tension` 1 against a fixed rigid surface and
`laugon` 1 (contact/sliding_elastic.py, SlidingElasticAugmented): a Lagrange
multiplier per integration point in the traction -(Lm + eps g) nu, augmented
after every converged iteration as FESlidingElasticInterface::Augment does.
Inputs of references/small_problems (generate_sliding_auglag.py), each
compared with FEBio 4.13.0 at e4df3f8 built with MKL 2024.2 Pardiso, one
thread (`febio/`; the augmentation reports in `febio/se_al_reports.json`):

    se_al_patch_to_target       smooth_aug 0, tolerance 0.1; the first two
                                time steps end at maxaug
    se_al_patch_to_quad_target  the same on the quad4 target
    se_al_smooth_shells         smooth_aug 1 on shells: every multiplier
                                zero, the penalty run
    se_al_dome_gaptol           tolerance 0, gaptol 0.02: the gap alone
                                decides
    se_al_two_steps             a penalty interface in step 1, an augmented
                                one declared in step 2

Dynamic runs with FINESSE's solver settings and a fixed time step
(generate_sliding_auglag_dynamic.py; reports in `febio/se_al_dyn_reports.json`;
DynamicAgainstFEBio): se_dyn_cantilever (the penalty form), se_al_dyn_cantilever,
se_al_dyn_late (a penalty of zero, then ramped), se_al_dyn_patch_maxaug2, and
se_al_dyn_cantilever_long, where FEBio and this code fail at the same time step.

Compared: every augmentation report of FEBio, in order (`D multiplier` and
`maximum gap`, which FEBio prints to 7 digits); every logged value at every
time, within a fraction of the largest value of its record (TOLERANCE). Not
compared: FEBio's iteration counts. The tangent here is the exact derivative
of the force (decision F2 of docs/design/shape_enforcement.md), FEBio's is
not; each time step converges to `dtol` 1e-7 at another iterate than
FEBio's, and with multipliers the iterate at which a pass is made carries
into the next pass, which is what the tolerances cover.

Measured December 7, 2026, CPU and an RTX 6000 Ada (cuda:0); iterations here
(CPU, GPU) against FEBio's, the reports' largest relative difference
(D multiplier, maximum gap), and the logged values' (displacement, stress,
contact, strain):

    se_al_patch_to_target       197, 196 / 412   2.9e-6, 7.0e-8   9.4e-8, 1.0e-7, 3.0e-7, 1.3e-7
    se_al_patch_to_quad_target  201, 196 / 414   4.3e-7, 6.1e-8   1.4e-6, 2.8e-6, 1.3e-6, 2.9e-6
    se_al_smooth_shells          45,  45 /  67   0,      6.4e-8   1.6e-10, 1.1e-9, 1.6e-10, 1.2e-8
    se_al_dome_gaptol            52,  52 /  65   3.6e-7, 2.7e-7   3.5e-10, 6.3e-9, 2.7e-10, 5.2e-9
    se_al_two_steps             118, 115 / 229   3.8e-7, 6.3e-8   9.1e-10, 2.5e-9, 1.6e-10, 1.2e-8

The same on both devices to the digits shown. FEBio's `D multiplier` of the
first pass of a time step is the largest difference: it is relative to the
multipliers, which the iterate of the pass before sets.

FEBio writes the `face_data` of se_al_two_steps from the interface of step
1, frozen at its end, through step 2 (the record reads the first interface
on the surface, which no longer acts); this code takes the same surface and
writes zeros for it in step 2, as it does for an interface that does not
act (analysis/steps.py, `_surface_owners`). That record is compared in step
1 only; the difference is listed in docs/design/shape_enforcement.md,
section 7.

Also here: the multipliers as history (kept, restored, in the restart
record), the tangent with multipliers that are not zero against central
differences, the release, the skip with zero tolerances, the refusals.
"""

import dataclasses
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.contact import sliding_elastic
from febio_warp.contact.sliding_elastic import SlidingElastic, SlidingElasticAugmented
from febio_warp.coverage import IMPLEMENTED, NOT_SUPPORTED
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

#: The tolerance on logged values, as a fraction of the largest value of a
#: record, about three times the largest measured (module docstring).
TOLERANCE = {
    "se_al_patch_to_target": 1e-6,
    "se_al_patch_to_quad_target": 1e-5,
    "se_al_smooth_shells": 5e-8,
    "se_al_dome_gaptol": 3e-8,
    "se_al_two_steps": 5e-8,
}
#: The augmentation reports, relative to FEBio's 7 digits, with a floor.
REPORTS = 1e-5
REPORTS_FLOOR = 1e-9


def load(case):
    import hashlib

    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def febio_reports(case):
    return json.loads((CASES / "febio" / "se_al_reports.json").read_text())[case]


def augmented_terms(system):
    return [t for t in system.all_terms if isinstance(t, SlidingElasticAugmented)]


class Coverage(unittest.TestCase):
    def test_runnable(self):
        for case in TOLERANCE:
            with self.subTest(case=case):
                _, model = load(case)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                notes = [e.note for e in report.entries if e.febio_name == "sliding-elastic"]
                self.assertTrue(any("augmented Lagrangian" in n for n in notes), notes)
        _, model = load("se_al_smooth_shells")
        notes = [e.note for e in inspect_model(model).entries if e.febio_name == "sliding-elastic"]
        self.assertIn("the run is the penalty run", notes[0])

    def test_smooth_aug_on_solids_is_refused(self):
        """smooth_aug 1 needs the stress of a solid under the facet; a
        primary surface on solid elements is refused with it."""
        from febio_warp.model.model import ElementBlock

        _, model = load("se_al_smooth_shells")
        facet = model.mesh.surfaces["leaflet"].facets[0]
        # A hex8 whose bottom face is the first facet of the primary surface.
        top = np.arange(4) + len(model.mesh.nodes)
        model.mesh.nodes = np.vstack([model.mesh.nodes, model.mesh.nodes[facet] + [0.0, 0.0, -1.0]])
        conn = np.concatenate([np.asarray(facet), top])[None, :].astype(np.int32)
        model.mesh.blocks.append(ElementBlock("solid", "hex8", conn, np.array([10000], dtype=np.int32)))
        model.domains.append(dataclasses.replace(model.domain_of("Leaflet"), name="solid"))
        status, note = sliding_elastic.inspect_contact(model.contact[0], model)
        self.assertEqual(status, NOT_SUPPORTED)
        self.assertIn("smooth_aug 1 on a primary surface of solid elements", note)
        model.contact[0].set("smooth_aug", 0)
        self.assertEqual(sliding_elastic.inspect_contact(model.contact[0], model)[0], IMPLEMENTED)

    def test_other_laugon_is_refused(self):
        _, model = load("se_al_patch_to_target")
        model.contact[0].set("laugon", "2")
        row = next(e for e in inspect_model(model).entries if e.febio_name == "sliding-elastic")
        self.assertIn("laugon '2'", row.note)


class AgainstFEBio(unittest.TestCase):
    def run_case(self, case):
        ref, model = load(case)
        system = build_system(model, device=DEVICE)
        terms = augmented_terms(system)
        self.assertEqual(len(terms), 1)
        results = run(system)
        return model, ref, results, terms[0]

    def compare_values(self, model, ref, results, tolerance, until=None):
        from febio_warp.output.logdata import log_records, record_values

        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, ref["records"], strict=True):
            name = ";".join(r.names)
            with self.subTest(record=name):
                t = np.array(theirs["times"])
                keep = np.ones(len(t), bool) if until is None or "contact" not in name else t <= until + 1e-9
                at = [int(np.argmin(abs(times - x))) for x in t[keep]]
                np.testing.assert_allclose(times[at], t[keep], rtol=0, atol=1e-9)
                mine = np.array([record_values(model, r, results.states[k]) for k in at])
                logged = np.array(theirs["values"])[keep]
                scale = abs(np.array(theirs["values"])).max()
                self.assertLessEqual(abs(mine - logged).max(), tolerance * scale)

    def compare(self, case, until=None):
        model, ref, results, term = self.run_case(case)
        tolerance = TOLERANCE[case]
        # Fewer iterations than FEBio's (module docstring); not pinned, since
        # they differ by a few between CPU and GPU.
        self.assertLess(sum(s.iterations for s in results.states[1:]), febio_reports(case)["iterations"])
        theirs = febio_reports(case)["reports"]
        mine = [[e[1], e[2]] for e in term.augment_log]
        self.assertEqual(len(mine), len(theirs))
        np.testing.assert_allclose(mine, theirs, rtol=REPORTS, atol=REPORTS_FLOOR)
        self.compare_values(model, ref, results, tolerance, until=until)
        return results, term

    def test_patch_to_target(self):
        _, term = self.compare("se_al_patch_to_target")
        # The first two time steps end at maxaug (11 passes each).
        passes = [e[0] for e in term.augment_log]
        self.assertEqual(passes[:22], list(range(11)) * 2)

    def test_quad4_target(self):
        self.compare("se_al_patch_to_quad_target")

    def test_smooth_aug_on_shells_is_the_penalty_run(self):
        results, term = self.compare("se_al_smooth_shells")
        self.assertTrue(all(e[1] == 0.0 and e[3] for e in term.augment_log))
        _, model = load("se_patch_to_target")
        penalty = run(build_system(model, device=DEVICE))
        # The same run: equal on CPU; on a GPU two runs differ by round-off (atomic sums).
        a, b = results.states[-1].displacement, penalty.states[-1].displacement
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * abs(b).max())

    def test_gaptol(self):
        _, term = self.compare("se_al_dome_gaptol")
        self.assertEqual(term.tolerance, 0.0)
        # Each time step ends with the largest gap below gaptol, and not at maxaug.
        last = [e for k, e in enumerate(term.augment_log) if e[3]]
        self.assertTrue(all(e[2] <= term.gaptol and e[0] < term.maxaug for e in last))

    def test_interface_declared_in_step_2(self):
        # FEBio's face_data reads the step-1 interface through step 2 (module docstring).
        results, term = self.compare("se_al_two_steps", until=1.0)
        self.assertAlmostEqual(results.states[-1].time, 2.0)
        # Step 2 starts from the penalty state with multipliers zero: the first report has D multiplier 1.
        self.assertEqual(term.augment_log[0][1], 1.0)


#: The dynamic inputs (generate_sliding_auglag_dynamic.py) and the tolerance
#: on their logged values, about three times the largest measured
#: (DynamicAgainstFEBio).
DYNAMIC = {
    "se_dyn_cantilever": 1e-7,
    "se_al_dyn_cantilever": 1e-7,
    "se_al_dyn_late": 1e-7,
    "se_al_dyn_patch_maxaug2": 1e-7,
}


def febio_dynamic_reports(case):
    return json.loads((CASES / "febio" / "se_al_dyn_reports.json").read_text())[case]


class DynamicAgainstFEBio(unittest.TestCase):
    """The same in a DYNAMIC analysis with the solver settings of the public
    FINESSE inputs, a fixed time step and dtol 1e-7 (generate_sliding_auglag_dynamic.py).

    Measured December 8, 2026, CPU and a Quadro RTX 8000 (the same to the
    digits shown): the reports' largest relative difference (D multiplier,
    maximum gap) and the logged values' (displacement, contact, strain):

        se_dyn_cantilever          (penalty)          1.4e-9, 3.3e-9, 2.7e-8
        se_al_dyn_cantilever       4.6e-7, 2.9e-7     2.2e-8, 1.1e-8, 2.6e-8
        se_al_dyn_late             4.4e-7, 4.1e-7     1.2e-8, 4.3e-9, 1.2e-8
        se_al_dyn_patch_maxaug2    2.9e-7, 4.4e-7     1.1e-8, 1.1e-8, 2.6e-8
        se_al_dyn_cantilever_long  4.6e-7, 3.0e-7     (FEBio stops at the same time)

    Every augmented input fails in FEBio a little later than it ends here
    (shape_enforcement.md, section 7); se_al_dyn_cantilever_long runs on to
    the failure, which this code reaches at the same time step.
    """

    def compare_dynamic(self, case):
        ref, model = load(case)
        system = build_system(model, device=DEVICE)
        results = run(system)
        terms = augmented_terms(system)
        if terms:
            theirs = febio_dynamic_reports(case)["reports"]
            mine = [[e[1], e[2]] for e in terms[0].augment_log]
            self.assertEqual(len(mine), len(theirs))
            np.testing.assert_allclose(mine, theirs, rtol=REPORTS, atol=REPORTS_FLOOR)
        AgainstFEBio.compare_values(self, model, ref, results, DYNAMIC[case])
        return terms

    def test_penalty_form(self):
        self.compare_dynamic("se_dyn_cantilever")

    def test_cantilever(self):
        self.compare_dynamic("se_al_dyn_cantilever")

    def test_penalty_zero_then_ramped(self):
        self.compare_dynamic("se_al_dyn_late")

    def test_patch_at_maxaug_2(self):
        (term,) = self.compare_dynamic("se_al_dyn_patch_maxaug2")
        # No time step makes more than maxaug + 1 passes.
        self.assertLessEqual(max(e[0] for e in term.augment_log), 2)

    def test_fails_where_febio_fails(self):
        """FEBio stops at its attempt at t = 0.0024 with a negative Jacobian
        (a fixed step: no retry); here the same attempt fails, after the same
        reports, and the last converged state keeps its multipliers."""
        from febio_warp.assembly.system import SolveError

        theirs = febio_dynamic_reports("se_al_dyn_cantilever_long")
        _, model = load_input("se_al_dyn_cantilever_long")
        system = build_system(model, device=DEVICE)
        term = augmented_terms(system)[0]
        with self.assertRaises(SolveError) as caught:
            run(system)
        last = caught.exception.results.states[-1].time
        dt = float(model.steps[0].control.get("step_size"))
        self.assertAlmostEqual(last + dt, theirs["failed_at"], places=12)
        mine = [[e[1], e[2]] for e in term.augment_log]
        self.assertEqual(len(mine), len(theirs["reports"]))
        np.testing.assert_allclose(mine, theirs["reports"], rtol=REPORTS, atol=REPORTS_FLOOR)
        self.assertTrue(term.restart_data()["multiplier"].any())


def load_input(case):
    """An input with no reference (FEBio did not end normally)."""
    return None, read_feb(CASES / "inputs" / f"{case}.feb")


class Multipliers(unittest.TestCase):
    """The multipliers as history, the release, and the skip."""

    def setUp(self):
        _, self.model = load("se_al_patch_to_target")
        self.system = build_system(self.model, device=DEVICE)
        self.term = augmented_terms(self.system)[0]
        self.state = State(0.6, wp.zeros(self.term.n, dtype=wp.vec3d, device=DEVICE))

    def test_kept_restored_and_in_the_restart_record(self):
        term = self.term
        term.update(self.state)
        lm = np.zeros(4 * term.count)
        lm[:5] = [1.0, 2.0, 3.0, 4.0, 5.0]
        term.multiplier.assign(lm)
        term.commit(None)
        np.testing.assert_array_equal(term.restart_data()["multiplier"][:5], lm[:5])
        term.multiplier.zero_()
        term.rollback()
        np.testing.assert_array_equal(term.multiplier.numpy(), lm)
        term.multiplier.zero_()
        term.begin_time_step()
        np.testing.assert_array_equal(term.multiplier.numpy(), lm)
        term.set_restart_data(None, self.state)
        self.assertFalse(term.multiplier.numpy().any())
        record = term.restart_data()
        term.set_restart_data({**record, "multiplier": lm}, self.state)
        np.testing.assert_array_equal(term.multiplier.numpy(), lm)

    def test_penalty_form_keeps_the_projection_only(self):
        # The penalty form has no multipliers, but its record keeps the
        # projection of each point, as FEBio's dump does (restart.md,
        # section 13, F1).
        _, model = load("se_patch_to_target")
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.all_terms if isinstance(t, SlidingElastic))
        self.assertNotIsInstance(term, SlidingElasticAugmented)
        self.assertEqual(sorted(term.restart_data()), ["facet", "where"])

    def test_update_on_every_pass_and_the_norms(self):
        term = self.term
        term.update(self.state)
        term.residual(self.state, None, wp.zeros(term.n, dtype=wp.vec3d, device=DEVICE))
        g = term.gap.numpy()
        eps = 30.0 * 0.6
        lm0 = 0.5 * np.ones_like(g) * (term.hit.numpy() >= 0)
        term.multiplier.assign(lm0)
        term.maxaug = 0  # converged at once: the update is still made
        self.assertTrue(term.augment(self.state, 0))
        np.testing.assert_allclose(term.multiplier.numpy(), lm0 + eps * g, rtol=1e-14, atol=1e-14)
        n0, n1 = np.sum(lm0**2), np.sum((lm0 + eps * g) ** 2)
        _, lnorm, maxgap, _ = term.augment_log[-1]
        self.assertAlmostEqual(lnorm, abs((n1 - n0) / n1), places=14)
        self.assertAlmostEqual(maxgap, abs(g).max(), places=14)
        self.assertIn("sliding interface # 1", term.report(term.augment_log[-1]))

    def test_skip_with_zero_tolerances(self):
        term = self.term
        term.tolerance = term.gaptol = 0.0
        term.update(self.state)
        term.multiplier.fill_(2.0)
        self.assertTrue(term.augment(self.state, 0))
        self.assertEqual(term.augment_log, [])

    def test_release_beyond_the_search_radius(self):
        """A point whose gap (positive into the target) exceeds the search
        radius loses its projection and its multiplier."""
        term = self.term
        term.update(self.state)
        term.residual(self.state, None, wp.zeros(term.n, dtype=wp.vec3d, device=DEVICE))
        hit = term.hit.numpy() >= 0
        self.assertTrue(hit.all())
        gaps = term.gap.numpy()
        term.multiplier.fill_(1.0)
        # The patch starts below the target (gaps negative). Lifted 3 mm, it
        # is through the target: each point keeps its facet (the ray still
        # meets its plane) with a gap of about 2 mm into it, above a search
        # radius of 1.
        entry = self.system.fields.entries_of("displacement")
        leaflet = entry[np.unique(self.model.mesh.block("Leaflet").connectivity)]
        u = np.zeros((term.n, 3))
        u[leaflet, 2] = 3.0
        lifted = State(0.6, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        term.search_radius = 1.0
        term.update(lifted)
        self.assertLess(gaps.max(), 0.0)
        released = term.hit.numpy() < 0
        self.assertTrue(released.any())
        self.assertFalse(term.multiplier.numpy()[released].any())


class TangentWithMultipliers(unittest.TestCase):
    """The tangent with multipliers that are not zero (the geometric part of
    a traction that is not the penalty's alone) against central differences."""

    def test_against_central_differences(self):
        from test_sliding_elastic import bulged_state, term_residual

        for case in ("se_al_patch_to_target", "se_al_patch_to_quad_target"):
            with self.subTest(case=case):
                _, model = load(case)
                system = build_system(model, device=DEVICE)
                term = augmented_terms(system)[0]
                state, u = bulged_state(system, model)
                system.update(state)
                rng = np.random.default_rng(3)
                term.multiplier.assign(rng.uniform(-20.0, 20.0, 4 * term.count) * (term.hit.numpy() >= 0))
                term.linearize(state, None)
                K = np.zeros((3 * system.n, 3 * system.n))
                for r, c, v in zip(term.rows.numpy(), term.cols.numpy(), term.vals.numpy()):
                    K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
                h = 1e-6
                entry = system.fields.entries_of("displacement")
                leaflet = entry[np.unique(model.mesh.block("Leaflet").connectivity)]
                for _ in range(4):
                    du = np.zeros_like(u)
                    du[leaflet] = rng.standard_normal((len(leaflet), 3))
                    fd = (term_residual(system, term, u + h * du) - term_residual(system, term, u - h * du)) / (2 * h)
                    np.testing.assert_allclose(-(K @ du.ravel()), fd.ravel(), rtol=0, atol=2e-8 * abs(fd).max())


class Gradients(unittest.TestCase):
    def test_adjoint_refuses_by_name(self):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("se_al_patch_to_target")
        system = build_system(model, device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "augmented Lagrangian enforcement"):
            check_parameter_gradients(system, lambda u: (0.0, np.zeros_like(u)))


if __name__ == "__main__":
    unittest.main()
