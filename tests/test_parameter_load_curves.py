# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Load curves on two parameters: mass damping `C` and contact potential `kc`.

DRAFT (loads, November 2026).

FEBio scales the value of the input by the load curve at the time being
solved. Here the value of the input stays a device array, a parameter of the
system, and the curve value is a factor passed beside it at each time, so a
gradient reaches the value of the input.

Against FEBio: references/small_problems, cases bk_mass_damping_ramped and
bk_contact_potential_ramped_kc (FEBio 4.13.0 at e4df3f8, the source build
without MKL; each reference names its build and the hash of its input),
compared to 1e-10 of the largest value of each record (FEBio's log has 12
digits; closer agreement was observed and is not relied on).

Without FEBio: a constant curve value v on a parameter a gives what the
parameter v a gives; and the adjoint gradient with respect to C and to kc
against central differences.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.loads import mass_damping
from febio_warp.model.model import LoadController, Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def constant_curve(model, value):
    """Add a load curve with one constant value; return its id."""
    lc_id = max(lc.id for lc in model.load_controllers) + 1
    params = Record("load_controller", {"id": str(lc_id), "type": "loadcurve"})
    params.set("interpolate", "LINEAR")
    model.load_controllers.append(LoadController(lc_id, "loadcurve", params, np.array([[0.0, value], [100.0, value]])))
    return lc_id


def damping_record(model):
    return next(r for r in model.loads if r.type == mass_damping.TYPE)


def contact_term(system):
    (term,) = [t for t in system.terms if getattr(t, "element_type", "") == "contact"]
    return term


class MassDampingCurve(unittest.TestCase):
    def test_ramped_damping_against_febio(self):
        """Displacement, velocity and stress over 100 steps with C on a load
        curve, and FEBio's iteration count with FEBio's damping stiffness,
        which uses the current C too."""
        ref, model = load("bk_mass_damping_ramped")
        entry = next(e for e in inspect_model(model).entries if e.febio_name == mass_damping.TYPE)
        self.assertIn("load curve", entry.note)
        system = build_system(model, device=DEVICE, damping_tangent="febio-4.13")
        results = run(system)
        # FEBio 4.13.0 at e4df3f8 takes 559 iterations, and so did this code
        # in every run so far (20 on cuda:0, November 29, 2026). The count
        # is the sum of 100 convergence decisions, so it may move by one or
        # two with round-off or another FEBio build: an allowance of 3. The
        # solution below is the check that matters.
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 559), 3)
        items, logged, names = record(ref, "uz")
        node = model.mesh.node_index(items)[0]
        self.assertEqual(len(results.states), len(logged))
        uz = np.array([s.displacement[node, 2] for s in results.states])
        vz = np.array([s.velocity[node, 2] for s in results.states])
        np.testing.assert_allclose(uz, logged[:, 0, names.index("uz")], rtol=0, atol=1e-10 * abs(logged[:, 0, 0]).max())
        np.testing.assert_allclose(vz, logged[:, 0, names.index("vz")], rtol=0, atol=1e-10 * abs(logged[:, 0, 1]).max())
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Part1"] for s in results.states])
        np.testing.assert_allclose(stress, logged, rtol=0, atol=1e-10 * abs(logged).max())

    def test_constant_curve_value_scales_C(self):
        """C = 4 on a curve that is 0.5 throughout is C = 2."""
        _, model = load("bk_mass_damping")
        model.steps[0].control.set("time_steps", 20)
        expected = run(build_system(model, device=DEVICE)).states[-1]
        damping_record(model).set("C", 4.0, lc=constant_curve(model, 0.5))
        system = build_system(model, device=DEVICE)
        mine = run(system).states[-1]
        # Two runs of 20 dynamic steps of the same problem: 1e-10 of the
        # largest value, where the wrong C would show in the first digit.
        for a, b in ((mine.displacement, expected.displacement), (mine.velocity, expected.velocity)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * abs(b).max())
        # The parameter is the value of the input, not the scaled one.
        np.testing.assert_array_equal(system.parameters()["mass damping.C"].numpy(), [4.0])

    def test_gradient_with_respect_to_C(self):
        """Adjoint against central differences through five dynamic steps
        with C on its curve: the gradient is with respect to the value of
        the input, and carries the curve value of each step."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("bk_mass_damping_ramped")
        control = model.steps[0].control
        control.set("time_steps", 5)
        control.child("solver").set("dtol", 1e-12)
        system = build_system(model, device=DEVICE)
        node = system.fields.entries_of("displacement", model.mesh.node_index([8]))[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node, 2] = 1.0
            return float(u[node, 2]), dJ

        rows = [r for r in check_parameter_gradients(system, output, rel_step=1e-4) if r.parameter.endswith(".C")]
        self.assertEqual(len(rows), 1)
        self.assertGreater(abs(rows[0].finite_difference), 0.0)
        self.assertLess(rows[0].relative_error, 1e-6)

    def test_what_is_accepted(self):
        _, model = load("bk_mass_damping_ramped")
        self.assertEqual(mass_damping.inspect_load(damping_record(model), model)[0], "implemented")
        damping_record(model).child("C").attrs["lc"] = "99"
        status, note = mass_damping.inspect_load(damping_record(model), model)
        self.assertEqual(status, "not yet supported")
        self.assertIn("load controller 99", note)


class ContactStiffnessCurve(unittest.TestCase):
    def test_ramped_kc_against_febio(self):
        """The two blocks of bk_contact_potential_patch pressed together with
        kc on a load curve: reaction force on the driven face and stress,
        with FEBio's form of the law."""
        ref, model = load("bk_contact_potential_ramped_kc")
        system = build_system(model, device=DEVICE, contact="febio-4.13")
        results = run(system)
        # FEBio 4.13.0 at e4df3f8 takes 93 iterations: 20 steps of four or
        # five, compared exactly. 20 runs on cuda:0 gave 93 every time
        # (November 29, 2026); if it is seen to move, give it an allowance.
        self.assertEqual(sum(s.iterations for s in results.states[1:]), 93)
        items, logged, names = record(ref, "Rz")
        nodes = model.mesh.node_index(items)
        mine = np.stack([s.reaction_force[nodes, 2] for s in results.states])
        logged = logged[:, :, names.index("Rz")]
        self.assertGreater(abs(logged[-1]).max(), 0.0)
        np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-10 * abs(logged).max())
        items, logged, _ = record(ref, "sx")
        stress = np.stack([np.concatenate([s.stress[b.name] for b in model.mesh.blocks]) for s in results.states])
        np.testing.assert_allclose(stress[:, np.array(items) - 1], logged, rtol=0, atol=1e-10 * abs(logged).max())

    def last_displacement(self, model, tier="febio-4.13"):
        system = build_system(model, device=DEVICE, contact=tier)
        return system, run(system).states[-1].displacement

    def test_constant_curve_value_scales_kc(self):
        """kc = 0.04 on a curve that is 0.25 throughout is kc = 0.01, in
        both forms of the law."""
        for tier in ("febio-4.13", "smooth"):
            with self.subTest(contact=tier):
                _, model = load("bk_contact_potential_patch")
                _, expected = self.last_displacement(model, tier)
                model.contact[0].set("kc", 0.04, lc=constant_curve(model, 0.25))
                system, mine = self.last_displacement(model, tier)
                # Two solves of the same problem: 1e-10 of the largest displacement.
                np.testing.assert_allclose(mine, expected, rtol=0, atol=1e-10 * abs(expected).max())
                # The parameter is the value that was set, not a computed one.
                np.testing.assert_array_equal(system.parameters()["potential.kc"].numpy(), [0.04])

    def test_no_contact_at_zero_or_negative_kc(self):
        """FEContactPotential does nothing at kc <= 0: the upper block passes
        into the range of the lower one and nothing pushes back."""
        for value in (0.0, -1.0):
            with self.subTest(curve_value=value):
                _, model = load("bk_contact_potential_patch")
                model.contact[0].set("kc", 0.01, lc=constant_curve(model, value))
                system = build_system(model, device=DEVICE, contact="febio-4.13")
                results = run(system)
                self.assertGreater(contact_term(system).pairs, 0)
                # The lower block stays undeformed: its stress is round-off
                # (1e-9 is the limit here), where contact gives 1e-3.
                self.assertLess(float(abs(results.states[-1].stress["PartLower"]).max()), 1e-9)

    def gradient_with_respect_to_kc(self, steps, factor):
        """Adjoint against central differences at the end of a run of
        `steps` steps, with the smooth form of the law (the form for
        gradients) and kc on its curve, whose value there is `factor`."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("bk_contact_potential_ramped_kc")
        control = model.steps[0].control
        control.set("time_steps", steps)
        control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE, contact="smooth")
        _, states = run(system, keep_states=True)
        self.assertGreater(contact_term(system).pairs, 0)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u, k=k):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        self.assertAlmostEqual(contact_term(system).kc_factor, factor, places=12)
        rows = [r for r in check_parameter_gradients(system, output, rel_step=1e-4) if r.parameter.endswith(".kc")]
        self.assertEqual(len(rows), 1)
        self.assertGreater(abs(rows[0].finite_difference), 0.0)
        # Central differences with a relative step of 1e-4 are good to about
        # 1e-8 here (4e-9 observed on both devices).
        self.assertLess(rows[0].relative_error, 1e-6)

    def test_gradient_with_respect_to_kc(self):
        """The first half of the run: the blocks are in contact (16 pairs)
        and the curve value is 1.5. About 1.5 s on CPU."""
        self.gradient_with_respect_to_kc(10, 1.5)

    @comprehensive_tier(
        "the kc gradient at the end of the whole run, curve value 2.5; about 3.5 s on CPU, 8 s on cuda:0"
    )
    def test_gradient_with_respect_to_kc_at_the_end_of_the_run(self):
        self.gradient_with_respect_to_kc(20, 2.5)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
