# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The tangent against the derivative of the residual, from few evaluations
(assembly/coloring.py).

DRAFT (reach and coloring, December 2026). FEBio has no counterpart for a
whole model; the reference is this code's own residual.

    groups      `disjoint_groups`: items that reach no entry in common.
    tangent     `tangent_by_differences`, the entries moved in groups,
                against the same differences taken one unknown at a time:
                the same blocks, in fewer evaluations.
    check       `check_tangent` on the cases of the forward sensitivities:
                the exact tangent is the derivative of the residual; the
                tangents known not to be (docs/design/sensitivity.md,
                section 4) are found, which also shows the check can fail.
    tape        `tangent_by_tape`, reverse passes of a `wp.Tape` with the
                rows seeded in groups: the assembled exact tangent to
                round-off, with no step, and what it does not see.

Tolerances. An exact tangent is held at 1e-7 of its largest entry;
measured on CPU, December 2026, with the step of 1e-6: 5e-10 or better on
every case here, the truncation and round-off of a central difference. The
grouped differences against one unknown at a time: 1e-9 of the largest
entry (the same differences of the same residual, with other entries moved
or not, which changes round-off and nothing else). The tape against the
assembled exact tangent: 1e-12 of the largest entry (measured 6e-16 or
better: the same derivative by two routes, both in closed form).
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_forward_sensitivity import states_of, system_of

from febio_warp.assembly.coloring import check_tangent, disjoint_groups, tangent_by_differences, tangent_by_tape
from febio_warp.assembly.system import State

wp.config.quiet = True


class GroupTests(unittest.TestCase):
    def test_members_of_a_group_reach_no_entry_in_common(self):
        reaches = [np.array([0, 1]), np.array([1, 2]), np.array([3]), None, np.array([], dtype=int), np.array([0, 3])]
        groups = disjoint_groups(reaches, 4)
        self.assertEqual(groups, [[0, 2], [1, 5]])  # 3 has no reach stated, 4 reaches nothing

    def test_random_reaches(self):
        rng = np.random.default_rng(0)
        reaches = [rng.choice(40, size=rng.integers(1, 5), replace=False) for _ in range(60)]
        groups = disjoint_groups(reaches, 40)
        self.assertEqual(sorted(j for g in groups for j in g), list(range(60)))
        for members in groups:
            entries = np.concatenate([reaches[j] for j in members])
            self.assertEqual(len(entries), len(set(entries.tolist())))
        self.assertLess(len(groups), 60)


def last_two(system):
    states = states_of(system)
    return states[-1], (states[-2] if states[-1].v is not None else None)


class TangentTests(unittest.TestCase):
    def one_at_a_time(self, system, state, before, rows, cols, h):
        """The same blocks with one unknown moved per pair of evaluations."""
        from febio_warp.assembly.coloring import _residual_function

        residual = _residual_function(system, state, before)
        free = system.fields.free
        u = state.u.numpy()
        blocks = np.zeros((len(rows), 3, 3))
        for j in np.flatnonzero(free.any(axis=1)):
            mine = np.flatnonzero(cols == j)
            for c in range(3):
                if free[j, c] == 0.0:
                    continue
                du = np.zeros_like(u)
                du[j, c] = h
                D = -(residual(u + du) - residual(u - du)) / (2.0 * h)
                blocks[mine, :, c] = D[rows[mine]]
        return blocks

    def test_grouped_differences_are_those_of_one_unknown_at_a_time(self):
        """On the shell patch under pressure, at the end of a dynamic run:
        98 entries in 18 groups or so, 6 evaluations per group."""
        system = system_of("sh_lee_sacks_pressure", 6)
        state, before = last_two(system)
        rows, cols, grouped, groups = tangent_by_differences(system, state, before)
        self.assertLess(6 * groups, 2 * int(system.fields.free.sum()))
        apart = self.one_at_a_time(system, state, before, rows, cols, 1e-6)
        self.assertGreater(abs(apart).max(), 0.0)
        np.testing.assert_allclose(grouped, apart, rtol=0.0, atol=1e-9 * abs(apart).max())

    def exact_is_the_derivative(self, case, **options):
        system = system_of(case, **options)
        state, before = last_two(system)
        result = check_tangent(system, state, before)
        self.assertGreater(result.scale, 0.0)
        self.assertLess(result.relative, 1e-7, msg=f"{case}: block {result.block}")
        self.assertEqual(result.evaluations, 6 * result.groups)
        return system, state, before, result

    def test_exact_tangents_are_derivatives(self):
        """Trusses; a solid under a follower pressure; shells with mass
        damping through dynamic steps (the mass and the damping are in the
        tangent of a dynamic state)."""
        self.exact_is_the_derivative("ch_truss_rest_length")
        self.exact_is_the_derivative("hex8_pressure")
        self.exact_is_the_derivative("sh_lee_sacks_pressure", steps=6)
        self.exact_is_the_derivative("bk_mass_damping", steps=5)

    def test_tangents_that_are_not_derivatives_are_found(self):
        """FEBio's symmetrized pressure stiffness, the tangent Newton uses,
        is off from the derivative by more than a percent of the largest
        entry (measured: 12 percent on this element)."""
        system, state, before, exact = self.exact_is_the_derivative("hex8_pressure")
        newton = check_tangent(system, state, before, exact=False)
        self.assertGreater(newton.relative, 1e-2)
        self.assertGreater(newton.relative, 1e5 * exact.relative)

    def test_a_state_that_is_not_converged_and_what_is_refused(self):
        """The tangent is the derivative at any state, not only at
        equilibrium. A state of a dynamic step needs the state before."""
        system = system_of("sh_lee_sacks_pressure", 3)
        state, before = last_two(system)
        u = state.u.numpy() + 1e-3 * np.random.default_rng(1).normal(size=(system.n, 3)) * system.fields.free
        moved = State(state.time, wp.array(u, dtype=wp.vec3d, device=DEVICE), v=state.v, a=state.a, dt=state.dt)
        self.assertLess(check_tangent(system, moved, before).relative, 1e-7)
        with self.assertRaises(ValueError):
            check_tangent(system, state)

    @comprehensive_tier("self-contact in both forms, and a leaflet with truss chords; about 5 s on CPU")
    def test_with_contact_the_smooth_form_is_a_derivative_and_febios_is_not(self):
        """Decision K7 of the contact note, seen by the check: with the
        smooth form the contact tangent is the derivative of the contact
        force; with FEBio's weights it is not (measured: 5e-4 of the
        largest entry of the whole tangent on the fold)."""
        options = dict(steps=30, dynamic=True)
        self.exact_is_the_derivative("sh_self_contact_fold", contact="smooth", **options)
        system = system_of("sh_self_contact_fold", contact="febio-4.13", **options)
        state, before = last_two(system)
        self.assertGreater(check_tangent(system, state, before).relative, 1e-5)
        self.exact_is_the_derivative(
            "vl_fold_truss_chords", contact="smooth", trusses="smooth", truss_smoothing_strain=0.02
        )


class TapeTests(unittest.TestCase):
    """-dR/du by reverse passes of the residual, three per group of rows."""

    def tape_is_the_assembled_tangent(self, case, **options):
        system = system_of(case, **options)
        state, before = last_two(system)
        result = check_tangent(system, state, before, method="tape")
        self.assertGreater(result.scale, 0.0)
        self.assertLess(result.relative, 1e-12, msg=f"{case}: block {result.block}")
        self.assertEqual(result.evaluations, 3 * result.groups)
        return system, state, before

    def test_tape_gives_the_exact_tangent_to_round_off(self):
        """Trusses, springs, a solid under a follower pressure, shells with
        mass and damping through dynamic steps, and self-contact in the
        smooth form. The differences agree with both at their own accuracy
        (1e-7 of the largest entry)."""
        for case, options in (
            ("ch_truss_rest_length", {}),
            ("ch_spring_chords", {}),
            ("hex8_pressure", {}),
            ("sh_lee_sacks_pressure", dict(steps=6)),
            ("bk_mass_damping", dict(steps=5)),
            ("sh_self_contact_fold", dict(steps=30, dynamic=True, contact="smooth")),
        ):
            with self.subTest(case=case):
                system, state, before = self.tape_is_the_assembled_tangent(case, **options)
                _, _, taped, _ = tangent_by_tape(system, state, before)
                _, _, differenced, _ = tangent_by_differences(system, state, before)
                np.testing.assert_allclose(taped, differenced, rtol=0.0, atol=1e-7 * abs(differenced).max())

    def test_the_tape_sees_only_what_is_recorded(self):
        """With FEBio's form of the contact potential the weights of the
        contact points follow the current configuration and are computed
        outside the kernels the tape records. The tape then holds them, as
        FEBio's tangent does, and gives that tangent to round-off; the
        differences move them and show that it is not the derivative. So
        the differences stay the judge of whether a tangent is a
        derivative, and the tape is the sharper comparison where the
        dependence is recorded."""
        system, state, before = self.tape_is_the_assembled_tangent(
            "sh_self_contact_fold", steps=30, dynamic=True, contact="febio-4.13"
        )
        self.assertGreater(check_tangent(system, state, before).relative, 1e-5)

    def test_what_is_refused(self):
        system = system_of("sh_lee_sacks_pressure", 3)
        state, before = last_two(system)
        with self.assertRaises(ValueError):
            check_tangent(system, state, before, method="adjoint")
        with self.assertRaises(ValueError):  # a dynamic state without the one before
            tangent_by_tape(system, state)

    @comprehensive_tier(
        "a leaflet with truss chords and contact, and two interfaces with tangents of their own; about 4 s"
    )
    def test_tape_with_chords_contact_and_shape_enforcement(self):
        self.tape_is_the_assembled_tangent(
            "vl_fold_truss_chords", contact="smooth", trusses="smooth", truss_smoothing_strain=0.02
        )
        self.tape_is_the_assembled_tangent("se_patch_to_target")
        self.tape_is_the_assembled_tangent("sl_fixed_curve")


if __name__ == "__main__":
    unittest.main()
