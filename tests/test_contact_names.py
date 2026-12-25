# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Self-contact of a surface under one name or two, and the settings a
contact potential does not read.

    names       a surface pair that names one surface twice, or two surfaces
                with the same facets, is one problem in FEBio
                (generate_contact_names.py). Here the two take different
                paths (one body or two, and another number of pairs), so
                their force and stiffness are compared at one state, for
                every form of the law, and the runs with FEBio develop at
                a2a2bdac. That a whole run is the same without the pairs of
                neighbors is in tests/test_contact_in_run.py
                (OneSurfaceUnderTwoNamesTests)
    settings    one that is not read is refused by name, and so is a load
                curve on one that does not follow it

Measured, CPU and CUDA: force and stiffness agree to 1e-14; the runs with
FEBio to 4e-12 (displacement) and 4e-11 (reaction force), with its iterations.
"""

import copy
import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.contact.in_run import _NO_EFFECT, _SETTINGS, TIERS, TYPES, ContactPotentialInRun
from febio_warp.io import read_feb
from febio_warp.model.model import Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class TwoNames(unittest.TestCase):
    def force_and_stiffness(self, case, tier):
        """The contact force, K x for one x, and the number of pairs, with
        the upper flap brought near the lower and every node moved a little."""
        _, model = load(case)
        system = build_system(model, device=DEVICE, contact=tier)
        (term,) = [t for t in system.terms if isinstance(t, ContactPotentialInRun)]
        X, rng = model.mesh.nodes, np.random.default_rng(0)
        u = 0.05 * rng.standard_normal(X.shape)
        upper = X[:, 2] > 0
        u[upper, 2] -= 1.7 * X[upper, 2]
        state = system.state()
        moved = np.zeros((system.n, 3))
        moved[system.fields.entries_of("displacement")] = u
        state.u.assign(moved)
        term.update(state)
        force = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        term.residual(state, None, force)
        term.linearize(state, None)
        K = term.contact_matrix(wp.ones(system.n, dtype=wp.vec3d, device=system.device))
        x = wp.array(rng.standard_normal((system.n, 3)), dtype=wp.vec3d, device=system.device)
        return force.numpy(), warp.sparse.bsr_mv(K, x).numpy(), term.pairs

    def test_force_and_stiffness_are_those_of_one_name(self):
        for tier in TIERS:
            with self.subTest(tier=tier):
                f1, k1, n1 = self.force_and_stiffness("cp_fold_neighbors", tier)
                f2, k2, n2 = self.force_and_stiffness("cp_fold_neighbors_two_names", tier)
                self.assertGreater(abs(f1).max(), 1.0)
                self.assertNotEqual(n1, n2)  # another path to the same force
                self.assertLess(abs(f1 - f2).max(), 1e-12 * abs(f1).max())
                self.assertLess(abs(k1 - k2).max(), 1e-12 * abs(k1).max())

    def compare(self, case):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        for rec in ref["records"]:
            nodes, logged = model.mesh.node_index(rec["items"]), np.array(rec["values"])
            if rec["data"] == ["ux", "uy", "uz"]:
                pairs = [(np.stack([s.displacement[nodes] for s in results.states]), logged)]
            else:
                self.assertEqual(rec["data"], ["uz", "Rz"])
                pairs = [
                    (np.stack([getattr(s, name)[nodes, 2] for s in results.states]), logged[..., k])
                    for k, name in enumerate(("displacement", "reaction_force"))
                ]
            for ours, febio in pairs:
                self.assertEqual(ours.shape, febio.shape)
                self.assertLess(abs(ours - febio).max() / abs(febio).max(), 1e-9)

    def test_two_names_against_febio(self):
        self.compare("cp_fold_two_names")

    @comprehensive_tier("the same with the pairs of neighbors, one name")
    def test_neighbors_against_febio(self):
        self.compare("cp_fold_neighbors")

    def test_neighbors_two_names_against_febio(self):
        self.compare("cp_fold_neighbors_two_names")


class Settings(unittest.TestCase):
    def test_a_setting_that_is_not_read_is_refused(self):
        _, model = load("cp_fold_neighbors")
        self.assertTrue(inspect_model(model).runnable)
        for kind in ("contact potential", "smooth contact potential"):
            changed = copy.deepcopy(model)
            (record,) = changed.contact
            record.attrs["type"] = kind
            record.children.append(Record("search_radius", value=1.0))
            report = inspect_model(changed)
            self.assertFalse(report.runnable)
            self.assertIn("setting(s) not read: search_radius", report.table())

    def test_a_setting_febio_does_not_use_has_no_effect(self):
        _, model = load("cp_fold_neighbors")
        model.contact[0].children.append(Record("penalty_sf", value=1.0))
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        self.assertIn("penalty_sf: no effect, as in FEBio", report.table())

    def curve_report(self, kind, *settings):
        """The coverage of the fold as an interface of type `kind` with the
        entries (tag, load curve or None) set, each beside its value."""
        _, model = load("cp_fold_neighbors")
        (record,) = model.contact
        record.attrs["type"] = kind
        record.set("w_tol", 0.0)  # the smooth form refuses another
        entries = [
            Record(tag, attrs={} if lc is None else {"lc": lc}, value=record.get(tag, 0)) for tag, lc in settings
        ]
        given = {tag for tag, _ in settings}
        record.children = [c for c in record.children if c.tag not in given] + entries
        report = inspect_model(model)
        return report, next(e.note for e in report.entries if e.febio_name == kind)

    def test_a_load_curve_that_is_not_followed_is_refused(self):
        """FEBio scales p, R_in, R_out, R0_min and w_tol by their curve at
        each time step and stops on a curve on the others. Here kc follows."""
        for kind in TYPES:
            for tag in _SETTINGS + _NO_EFFECT:
                with self.subTest(kind=kind, tag=tag):
                    report, note = self.curve_report(kind, (tag, "1"))
                    if tag == "kc":
                        self.assertTrue(report.runnable, msg=note)
                    else:
                        self.assertFalse(report.runnable)
                        self.assertIn(f"load curve on {tag} is not followed (that of kc is)", note)

    def test_a_load_curve_on_kc_that_would_be_lost_is_refused(self):
        """A controller the input does not have, and a curve on an earlier
        entry of two, which stays in force in FEBio when the last has none.
        With one on the last, that one holds in both."""
        for kind in TYPES:
            for lc in ("0", "", "99"):
                with self.subTest(kind=kind, lc=lc):
                    report, note = self.curve_report(kind, ("kc", lc))
                    self.assertFalse(report.runnable)
                    self.assertIn(f"load curve on kc: no load controller with id {lc!r}", note)
            with self.subTest(kind=kind, given="twice"):
                report, note = self.curve_report(kind, ("kc", "1"), ("kc", None))
                self.assertFalse(report.runnable)
                self.assertIn("load curve on kc, which is given twice", note)
                report, note = self.curve_report(kind, ("kc", "1"), ("kc", "1"))
                self.assertTrue(report.runnable, msg=note)


if __name__ == "__main__":
    unittest.main()
