# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The constant body force (FEBio's `const` and `body force`).

DRAFT (loads, November 2026).

Against FEBio: references/small_problems, case bk_body_force (FEBio 4.13.0 at
e4df3f8, the source build without MKL; the reference names its build and the
hash of its input). Displacement, reaction force and stress of every state are
compared to 1e-10 of the largest value of each record. What was observed is
closer, 1e-12 on CPU and on cuda:0 (November 29, 2026), which is the last
digit of FEBio's log; the test does not rely on that. The iteration count is
compared exactly: three iterations per step, none of them near a tolerance. The suite problems with this load (dy01,
dy02, dy17, sh10, sh32, sh34) are in test_febio_suite.py.

Without FEBio: a free body under a constant body force has a closed form on
every domain that carries mass; and the adjoint gradient with respect to the
force vector against central differences, static and dynamic.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import CoverageError
from febio_warp.io import read_feb
from febio_warp.loads import body_force
from febio_warp.model.model import Record

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
SMALL_MESHES = ROOT / "references" / "small_meshes"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def const_record(model):
    return next(r for r in model.loads if r.type == body_force.TYPE)


class FebioAgreementTests(unittest.TestCase):
    def test_static_column_with_a_prescribed_face(self):
        """Two hex8 under a ramped body force with components on two load
        curves, the top face moved by a prescribed displacement. The reaction
        force at the prescribed components counts the body force there, as
        FEBio's does (FEResidualVector::Assemble)."""
        ref, model = load("bk_body_force")
        system = build_system(model, device=DEVICE)
        results = run(system)
        # FEBio 4.13.0 takes 30 equilibrium iterations on this input (full Newton).
        self.assertEqual(sum(s.iterations for s in results.states[1:]), 30)
        for record, mine in zip(
            ref["records"],
            (
                np.stack([s.displacement for s in results.states]),
                np.stack([s.reaction_force for s in results.states]),
                np.stack([s.stress["Part1"] for s in results.states]),
            ),
        ):
            logged = np.array(record["values"])
            self.assertEqual(mine.shape, logged.shape)
            np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-10 * abs(logged).max(), err_msg=record["data"][0])

    def test_beams_move_against_febio_beams(self):
        """FEBio's `linear-beam` takes a body force in the opposite direction
        to its solids and trusses; here one load has one direction. So the
        beams of bm_body_force move away from FEBio's, and with the load's
        sign changed they are FEBio's (deviations.md, row 17b)."""
        ref = json.loads((CASES / "febio_dev" / "bm_body_force.json").read_text())
        deck = CASES / ref["input"]
        self.assertEqual(hashlib.sha256(deck.read_bytes()).hexdigest(), ref["input_sha256"])
        febio = np.array(ref["records"][0]["values"])[-1]
        model = read_feb(deck)
        same_sign = run(build_system(model, device=DEVICE)).states[-1].displacement
        self.assertLess((same_sign * febio).sum(), -0.9 * (febio**2).sum())
        record = const_record(model)
        for c in "yz":
            record.set(c, -float(record.get(c)))
        reversed_sign = run(build_system(model, device=DEVICE)).states[-1].displacement
        np.testing.assert_allclose(reversed_sign, febio, rtol=0, atol=1e-9 * abs(febio).max())

    def test_reaction_counts_the_body_force_at_prescribed_components(self):
        """Without the body force term the reaction at the prescribed
        components would be the internal force alone, off from FEBio's by the
        load on those nodes. So: the reaction equals the internal force minus
        the lumped load m_i f there, the difference is not zero, and it is
        zero at the fixed components (FEBio reports no reaction there)."""
        ref, model = load("bk_body_force")
        system = build_system(model, device=DEVICE)
        results = run(system)
        term = next(t for t in system.terms if isinstance(t, body_force.BodyForce))
        final = results.states[-1]
        # The load on each entry at the last time, where both curves are 1.
        record = const_record(model)
        f = np.array([float(record.get(c, 0.0)) for c in "xyz"])
        expected = np.zeros_like(final.reaction_force)
        expected[term.entries.numpy()] = -term.lumped_mass.numpy()[:, None] * f
        # Switch the flag off: what `collect` then reports is the reaction
        # without the load.
        term.counts_in_reaction = False
        without = run(system).states[-1].reaction_force
        difference = final.reaction_force - without
        prescribed = np.abs(difference) > 0
        self.assertTrue(prescribed.any())
        np.testing.assert_allclose(
            difference[prescribed], expected[prescribed], rtol=0, atol=1e-10 * abs(expected).max()
        )
        # And the one FEBio logged is the one with the load.
        logged = np.array(ref["records"][1]["values"])[-1]
        self.assertGreater(abs(without - logged).max(), 1e-3 * abs(logged).max())

    def test_generic_body_force_is_the_same_load(self):
        """`body force` with the vector `force` (FEGenericBodyForce) gives
        what `const` gives with the same components and one load curve."""
        _, model = load("bk_body_force")
        const = const_record(model)
        const.child("x").attrs["lc"] = "1"
        expected = run(build_system(model, device=DEVICE)).states[-1].displacement
        generic = Record("body_load", {"type": body_force.GENERIC_TYPE})
        generic.set("force", np.array([0.03, 0.0, 0.08]), lc="1")
        model.loads[model.loads.index(const)] = generic
        self.assertTrue(inspect_model(model).runnable)
        mine = run(build_system(model, device=DEVICE)).states[-1].displacement
        # Two solves of the same problem: 1e-10 of the largest displacement,
        # well inside what a solve to dtol leaves and far from a wrong curve.
        np.testing.assert_allclose(mine, expected, rtol=0, atol=1e-10 * abs(expected).max())


class ClosedForm(unittest.TestCase):
    def free_body(self, name, f):
        model = read_feb(SMALL_MESHES / f"{name}.feb")
        model.boundary = []
        load = Record("body_load", {"type": body_force.TYPE})
        for tag, value in zip("xyz", f):
            load.set(tag, float(value))
        model.loads = [load]
        control = model.steps[0].control
        control.set("analysis", "DYNAMIC")
        control.set("time_steps", 4)
        control.set("step_size", 0.25)
        return model

    def test_free_body_accelerates_along_minus_f(self):
        """Nothing holds the body, so M a = -M f: every entry has the
        acceleration -f whatever its mass, and the body stays stress free.
        FEBio's default time integration is exact for a constant
        acceleration, starting from FEBio's initial acceleration, so
        u = -f t^2 / 2 and v = -f t at every step (suite dy01 and sh32 are
        this case with f = (0, 0, 1)). On a solid, on shells (both faces),
        and on shells with trusses, where three kinds of mass meet."""
        f = np.array([0.3, -0.2, 0.5])
        for name in ("hex_block", "shell_patch", "shell_patch_truss_chords"):
            with self.subTest(mesh=name):
                system = build_system(self.free_body(name, f), device=DEVICE)
                _, states = run(system, keep_states=True)
                for state in states:
                    t = state.time
                    np.testing.assert_allclose(state.u.numpy(), np.tile(-f * t * t / 2, (system.n, 1)), atol=1e-10)
                    np.testing.assert_allclose(state.v.numpy(), np.tile(-f * t, (system.n, 1)), atol=1e-10)

    def test_total_load_is_the_mass_times_f(self):
        """The row sums of the consistent mass add up to the mass of the
        part: density times volume for the solid."""
        model = self.free_body("hex_block", (0.0, 0.0, 1.0))
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.terms if isinstance(t, body_force.BodyForce))
        material = model.material(model.domain_of(model.mesh.blocks[0].name).material)
        nodes = model.mesh.nodes
        volume = np.prod(nodes.max(axis=0) - nodes.min(axis=0))
        self.assertAlmostEqual(
            float(term.lumped_mass.numpy().sum()), float(material.params.get("density", 1.0)) * volume, places=12
        )


class GradientTests(unittest.TestCase):
    def check(self, system, node):
        from febio_warp.sensitivity.check import check_parameter_gradients

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node] = (1.0, 0.5, -0.7)
            return float((u[node] * dJ[node]).sum()), dJ

        rows = [r for r in check_parameter_gradients(system, output, rel_step=1e-4) if r.parameter.endswith(".force")]
        self.assertEqual(len(rows), 3)
        self.assertGreater(min(abs(r.finite_difference) for r in rows), 0.0)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference) / abs(r.finite_difference), 1e-6, msg=str(r.index))

    def test_gradient_with_respect_to_the_force_static(self):
        """Adjoint against central differences for the three components of
        the force, through the static equilibrium of bk_body_force. The run
        stops at time 0.3, where the load curve of x is at 0.6 and that of z
        at 0.3 (y has none), so the factor of each component is in the
        gradient."""
        _, model = load("bk_body_force")
        const_record(model).set("y", 0.02)
        control = model.steps[0].control
        control.set("time_steps", 3)
        control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.terms if isinstance(t, body_force.BodyForce))
        run(system)
        np.testing.assert_allclose(np.array(term.factor), (0.6, 1.0, 0.3), atol=1e-12)
        self.check(system, system.fields.entries_of("displacement", model.mesh.node_index([8]))[0])

    def test_gradient_with_respect_to_the_force_dynamic(self):
        """The same through three dynamic steps. The load is on at time zero,
        so the run starts from FEBio's initial accelerations, which depend on
        the force; the reverse sweep carries that too."""
        _, model = load("bk_body_force")
        load_record = const_record(model)
        load_record.set("y", 0.02)
        for tag in "xz":
            load_record.child(tag).attrs.pop("lc")
        control = model.steps[0].control
        control.set("analysis", "DYNAMIC")
        control.set("time_steps", 3)
        control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        self.check(system, system.fields.entries_of("displacement", model.mesh.node_index([8]))[0])


class Coverage(unittest.TestCase):
    def test_what_is_accepted(self):
        _, model = load("bk_body_force")
        record = const_record(model)
        self.assertEqual(body_force.inspect_load(record, model)[0], "implemented")
        record.attrs["elem_set"] = "Part1"
        self.assertEqual(body_force.inspect_load(record, model)[0], "implemented")
        record.attrs["elem_set"] = "some_elements"
        status, note = body_force.inspect_load(record, model)
        self.assertEqual(status, "not yet supported")
        self.assertIn("not in the model", note)
        with self.assertRaises(CoverageError):
            build_system(model, device=DEVICE)

    def test_only_the_named_part_is_loaded(self):
        """With `elem_set` naming one of two parts, the entries of the other
        carry no load; without it both do."""
        model = read_feb(CASES / "inputs" / "bk_contact_potential_patch.feb")
        record = Record("body_load", {"type": body_force.TYPE, "elem_set": "PartUpper"})
        record.set("z", 1.0)
        model.loads.append(record)
        self.assertTrue(inspect_model(model).runnable)

        def loaded():
            system = build_system(model, device=DEVICE)
            term = next(t for t in system.terms if isinstance(t, body_force.BodyForce))
            return set(term.entries.numpy().tolist())

        upper, lower = (
            set(np.unique(b.connectivity).tolist())
            for b in sorted(model.mesh.blocks, key=lambda b: b.name != "PartUpper")
        )
        self.assertFalse(upper & lower)
        self.assertEqual(loaded(), upper)
        del record.attrs["elem_set"]
        self.assertEqual(loaded(), upper | lower)

    def test_a_fixed_rigid_part_carries_no_load(self):
        """FEBio's rigid body that is fixed has no equations; here the part
        has no domain term with mass, so the load skips it."""
        model = read_feb(CASES / "inputs" / "se_patch_to_target.feb")
        record = Record("body_load", {"type": body_force.TYPE})
        record.set("z", 1.0)
        model.loads.append(record)
        from febio_warp.constraints import rigid_parts

        system = build_system(model, device=DEVICE)
        term = next(t for t in system.terms if isinstance(t, body_force.BodyForce))
        loaded = set(term.entries.numpy().tolist())

        def entries(blocks):
            nodes = np.unique(np.concatenate([b.connectivity.ravel() for b in blocks]))
            return set(system.fields.entries_of("displacement", nodes).tolist())

        rigid = [b for b in model.mesh.blocks if rigid_parts.is_fixed_rigid_part(model, b.name)]
        moving = [b for b in model.mesh.blocks if b not in rigid]
        self.assertEqual(len(rigid), 1)
        self.assertFalse(loaded & entries(rigid))
        self.assertTrue(entries(moving) <= loaded)

    def test_settings_not_read_are_refused(self):
        _, model = load("bk_body_force")
        record = const_record(model)
        record.set("some_setting", 1)
        status, note = body_force.inspect_load(record, model)
        self.assertEqual((status, note), ("not yet supported", "setting(s) not read: some_setting"))
        generic = Record("body_load", {"type": body_force.GENERIC_TYPE})
        generic.set("force", np.array([0.0, 1.0]))
        self.assertIn("three numbers", body_force.inspect_load(generic, model)[1])

    def test_hex8_through_warp_fem_carries_the_load(self):
        """The other choice of solid element has the same mass (since
        November 30, 2026; tests/test_tet4_mass.py), so the load is the same
        vector: the residual at rest, at the end of the ramp."""
        from febio_warp.assembly.system import State

        residuals = []
        for solids in ("dedicated", "warp.fem"):
            _, model = load("bk_body_force")
            system = build_system(model, device=DEVICE, solids=solids)
            state = State(1.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
            system.update(state)
            residuals.append(system.residual(state).numpy().copy())
        self.assertGreater(abs(residuals[0]).max(), 1e-3)
        np.testing.assert_allclose(residuals[1], residuals[0], rtol=0, atol=1e-15)

    def test_density_is_reported_as_read_in_a_static_analysis(self):
        """The body force is density times f, so the report must not call
        the density without effect in a static step when the model has the
        load; without the load it still does."""
        _, model = load("bk_body_force")

        def density():
            return next(e for e in inspect_model(model).entries if e.febio_name == "density")

        self.assertEqual(density().status, "implemented")
        self.assertIn("body force", density().note)
        model.loads.remove(const_record(model))
        self.assertEqual(density().status, "no effect here")

    def test_density_of_trusses_and_beams_in_a_static_analysis(self):
        """The same for the parts of two-node elements: read through the body
        force, without effect without one."""
        const = const_record(load("bk_body_force")[1])
        for case, kind in (("cs_truss_cut", "linear truss"), ("bm_cantilever_3d", "linear-beam")):
            model = read_feb(CASES / "inputs" / f"{case}.feb")
            material = next(m for m in model.materials if m.type == kind)
            if material.params.child("density") is None:
                material.params.set("density", 1.0)

            def density(model=model, material=material):
                where = f"material {material.name}"
                rows = [e for e in inspect_model(model).entries if e.febio_name == "density" and e.where == where]
                self.assertEqual(len({(e.status, e.note) for e in rows}), 1)  # one row per part
                return rows[0]

            with self.subTest(kind):
                self.assertEqual(density().status, "no effect here")
                model.loads.append(const)
                self.assertEqual(density().status, "implemented")
                self.assertIn("body force", density().note)

    def test_a_density_on_a_load_curve_is_refused_where_it_is_used(self):
        """The mass is computed once, so it would not follow the curve: with
        a body force of the model or of a step, and with inertia."""
        _, model = load("bk_body_force")
        model.materials[0].params.child("density").attrs["lc"] = "1"

        def refused():
            missing = inspect_model(model).missing()
            self.assertEqual({e.febio_name for e in missing}, {"density"} if missing else set())
            return any("on a load curve" in e.note for e in missing)

        self.assertTrue(refused())
        record = const_record(model)
        model.loads.remove(record)
        self.assertFalse(refused())
        model.steps[0].loads.append(record)
        self.assertTrue(refused())
        model.steps[0].loads.remove(record)
        model.steps[0].control.set("analysis", "DYNAMIC")
        self.assertTrue(refused())

    def test_a_density_on_a_load_curve_counts_only_on_a_loaded_part(self):
        model = read_feb(CASES / "inputs" / "bk_contact_potential_patch.feb")
        record = Record("body_load", {"type": body_force.TYPE, "elem_set": "PartUpper"}, None, [Record("z", {}, 1.0)])
        model.loads.append(record)
        lower = next(b.name for b in model.mesh.blocks if b.name != "PartUpper")
        materials = [model.domain_of(name).material for name in ("PartUpper", lower)]
        self.assertNotEqual(*materials)
        for material, refused in zip(materials, (True, False)):
            density = model.material(material).params.child("density")
            density.attrs["lc"] = "1"
            self.assertEqual(inspect_model(model).runnable, not refused)
            del density.attrs["lc"]

    def test_a_rigid_density_on_a_load_curve_is_refused_with_a_body_force(self):
        """FERigidSolidDomain::BodyForce reads the density at every
        evaluation. The mass is computed once, so without a body force on
        the body the curve has no effect."""
        model = read_feb(CASES / "inputs" / "rb_spin.feb")
        body = model.mesh.blocks[0].name
        density = model.material(model.domain_of(body).material).params.child("density")
        density.attrs["lc"] = "1"
        self.assertTrue(inspect_model(model).runnable)
        model.loads.append(Record("body_load", {"type": body_force.TYPE}, None, [Record("z", {}, 1.0)]))
        missing = inspect_model(model).missing()
        self.assertEqual([e.febio_name for e in missing], ["density"])
        self.assertIn("give a constant", missing[0].note)
        del density.attrs["lc"]
        self.assertTrue(inspect_model(model).runnable)

    def test_select_load_needs_the_domains(self):
        """Without the domain terms a body load would be zero silently."""
        from febio_warp.analysis.steps import select_load

        _, model = load("bk_body_force")
        with self.assertRaises(ValueError):
            select_load(const_record(model), model, None, None, DEVICE)

    def test_a_force_that_varies_in_space_is_refused(self):
        _, model = load("bk_body_force")
        generic = Record("body_load", {"type": body_force.GENERIC_TYPE})
        generic.set("force", "0,0,X", type="math")
        status, note = body_force.inspect_load(generic, model)
        self.assertEqual(status, "not yet supported")
        self.assertIn("constant vector", note)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
