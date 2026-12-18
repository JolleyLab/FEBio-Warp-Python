"""The outputs of shape enforcement by sliding-elastic (handoff AM, part AM4), against FEBio.

FEBio's plot variables of a `sliding-elastic` surface (output/registry.py,
contact/sliding_elastic.py, `surface_data`):

    contact force      FEPlotContactForce, one vector per surface: m_Ft, the
                       sum of the forces LoadVector assembles at the
                       surface's nodes
    contact pressure   FEPlotContactPressure, per facet, the mean of m_Ln
                       over the points, with the multiplier in it
    contact traction   FEPlotContactTraction, per facet, the mean of
                       m_tr = -nu m_Ln
    contact gap        FEPlotContactGap

and the nodal force of the term (`Term.nodal_force`, assembly/system.py),
which FEBio does not write: its sum over the primary surface is FEBio's
`contact force`.

Inputs of references/small_problems (generate_sliding_auglag.py), each with
FEBio's plot file stored beside its reference, from the build with MKL
Pardiso at e4df3f8:

    se_plot_patch_to_target     se_patch_to_target with the four variables
                                (penalty)
    se_al_plot_patch_to_target  se_al_patch_to_target with them (augmented,
                                `smooth_aug` 0, `tolerance` 0.1)

FEBio's plot file is in single precision. Measured December 8, 2026 on CPU:
the penalty form within 2e-8 of the largest value of each variable (the
contact force the same in single precision); the augmented form within
3e-7, which is the agreement of the run itself (the iterates differ,
decision F2; tests/test_sliding_elastic_auglag.py). After the last
augmentation of a time step FEBio's values are those of the last residual,
with the multipliers from before the augmentation, and so are these.

An output exposes no parameter, so there is no gradient check.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import Term
from febio_warp.contact.sliding_elastic import SlidingElastic, SlidingElasticAugmented
from febio_warp.io import read_feb, read_xplt
from febio_warp.io.xplt import plot_file_from_results
from febio_warp.output import registry

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
VARIABLES = ("contact force", "contact pressure", "contact traction", "contact gap")
#: Largest difference from FEBio's plot file, as a fraction of the largest
#: value of the variable on the surface.
TOLERANCE = {"se_plot_patch_to_target": 1e-6, "se_al_plot_patch_to_target": 3e-6}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def term_of(system) -> SlidingElastic:
    return next(t for t in system.all_terms if isinstance(t, SlidingElastic))


def primary_entries(system, model, term):
    nodes = np.unique(np.concatenate(model.mesh.surfaces[term.surface_names[0]].facets))
    return system.fields.entries_of("displacement", nodes)


class Registered(unittest.TestCase):
    def test_contact_force_as_febio_types_it(self):
        variable = registry.plot_variable("contact force")
        self.assertEqual(variable.febio_class, "FEPlotContactForce")
        self.assertEqual(
            (variable.category, variable.type, variable.fmt), ("surface", registry.PLT_VEC3F, registry.FMT_REGION)
        )

    def test_the_coverage_report_lists_them_as_written(self):
        _, model = load("se_plot_patch_to_target")
        rows = {e.febio_name: e.status for e in inspect_model(model).entries if e.febio_name in VARIABLES}
        self.assertEqual(rows, dict.fromkeys(VARIABLES, "implemented"))


class AgainstFEBio(unittest.TestCase):
    def compare(self, case):
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        results, states = run(system, keep_states=True)
        mine = plot_file_from_results(model, results)
        theirs = read_xplt(CASES / "febio" / f"{case}.xplt")
        np.testing.assert_allclose(mine.times, theirs.times, rtol=0, atol=1e-7)  # single precision
        for name in VARIABLES:
            want = theirs.variable(name)
            got = mine.variable(name)
            self.assertEqual(sorted(got), sorted(want), name)
            for surface in want:
                with self.subTest(variable=name, surface=surface):
                    scale = abs(want[surface]).max()
                    self.assertLessEqual(abs(got[surface] - want[surface]).max(), TOLERANCE[case] * max(scale, 1.0))
        # Time zero: FEBio writes no force, pressure or traction there.
        for name in ("contact force", "contact pressure", "contact traction"):
            self.assertFalse(theirs.variable(name)[term.surface_names[0]][0].any())
        return model, system, term, results, states, theirs

    def test_penalty(self):
        self.compare("se_plot_patch_to_target")

    def test_augmented(self):
        self.compare("se_al_plot_patch_to_target")


class NodalForce(unittest.TestCase):
    """`Term.nodal_force` summed over the primary surface is `contact force`."""

    def check(self, case):
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        results, states = run(system, keep_states=True)
        theirs = read_xplt(CASES / "febio" / f"{case}.xplt").variable("contact force")
        primary, secondary = term.surface_names
        entries = primary_entries(system, model, term)
        last = states[-1]
        data = term.surface_data(None)
        force = term.nodal_force(last)
        total = force[entries].sum(axis=0)
        # Every entry the term acts on is a primary node: the target is fixed.
        self.assertEqual(abs(np.delete(force, entries, axis=0)).max(), 0.0)
        np.testing.assert_allclose(total, data[primary]["contact force"], rtol=1e-12, atol=1e-12 * abs(total).max())
        np.testing.assert_allclose(data[secondary]["contact force"], -total, rtol=1e-12)
        np.testing.assert_allclose(total, theirs[primary][-1, 0], rtol=0, atol=TOLERANCE[case] * abs(total).max())
        np.testing.assert_allclose(results.states[-1].surface[primary]["contact force"], total, rtol=1e-12)
        return term, last, total

    def test_penalty(self):
        term, last, total = self.check("se_plot_patch_to_target")
        self.assertNotIsInstance(term, SlidingElasticAugmented)
        # The default: the residual into zeros after an update. Two
        # evaluations of the same residual, compared at 1e-12 of the largest
        # entry and not bit for bit: the residual is summed into the nodes
        # by atomic adds, whose order on a GPU changes from run to run, so an
        # entry can move in its last bit (8 of 657 entries by 3.6e-15 of 15,
        # in 1 run of 30 on a Quadro RTX 8000; Handoff BG5). The override
        # that is not the default (the augmented test below) differs by more
        # than 1e-3 of the largest entry.
        default = Term.nodal_force(term, last)
        np.testing.assert_allclose(term.nodal_force(last), default, rtol=0, atol=1e-12 * abs(default).max())

    def test_augmented_is_the_force_of_the_last_residual(self):
        """After the last augmentation the multipliers are the next pass's;
        the force in equilibrium, which FEBio sums, is that of the
        multipliers before it, and the multipliers stay as augmented."""
        term, last, total = self.check("se_al_plot_patch_to_target")
        self.assertIsInstance(term, SlidingElasticAugmented)
        after = term.multiplier.numpy().copy()
        self.assertTrue(term._augmented_since_update)
        again = term.nodal_force(last)
        np.testing.assert_array_equal(term.multiplier.numpy(), after)
        # With the multipliers the augmentation set, the force is not that.
        evaluated = Term.nodal_force(term, last)
        self.assertGreater(abs(evaluated - again).max(), 1e-3 * abs(again).max())


if __name__ == "__main__":
    unittest.main()
