# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's plot variable `surface reaction force` (output/registry.py).

FEBio counterpart: FEPlotNetSurfaceReactionForce (FEBioMechPlot.cpp), a
surface variable with one vector per surface: the sum over the nodes of the
surface of the nodal reaction load of x, y and z (FENode::get_load3). FEBio
writes it for the surface a request names
(`<var type="surface reaction force" surface="name"/>`).

Against FEBio on `bk_surface_reaction_force` of references/small_problems: a
block held on one face under two dead loads, with the variable requested on
two surfaces. FEBio's plot file is stored with the reference; it is in
single precision, so the sums are also compared with the nodal reactions of
FEBio's log, which has 12 digits.

The variable is an output of the reactions the run already holds: it
exposes no parameter, so there is no gradient check.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.io import read_feb, read_xplt, write_xplt
from warp_febio.io.xplt import plot_file_from_results
from warp_febio.output import registry
from warp_febio.results import Results, StateResult

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "bk_surface_reaction_force"
NAME = "surface reaction force"
# The dead loads of the input at the end of the ramp: the body force, which
# FEBio applies as -density f over the volume, and the nodal forces.
LOAD = np.array([-0.02 * 2.0 * 8.0, 0.0, 9 * 0.004])


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def surface_nodes(model, name):
    return np.unique(np.concatenate(model.mesh.surfaces[name].facets))


def surface_values(plot_file, state=-1):
    """{surface name: vector} of the variable in one state of a plot file."""
    names = {s.id: s.name for s in plot_file.surfaces}
    out = {}
    for item, data in zip(plot_file.dictionary["surface"], plot_file.states[state].data["surface"]):
        if item.name == NAME:
            out.update({names[k]: np.asarray(v, dtype=np.float64) for k, v in data.items()})
    return out


class ProducerTests(unittest.TestCase):
    """The producer on a state made by hand. No device."""

    def setUp(self):
        _, self.model = load()
        count = len(self.model.mesh.nodes)
        self.reaction = np.random.default_rng(0).normal(size=(count, 3))
        self.state = StateResult(time=0.0, displacement=np.zeros((count, 3)), reaction_force=self.reaction)

    def test_registered_as_febio_types_it(self):
        variable = registry.plot_variable(NAME)
        self.assertEqual(variable.febio_class, "FEPlotNetSurfaceReactionForce")
        self.assertEqual(
            (variable.category, variable.type, variable.fmt), ("surface", registry.PLT_VEC3F, registry.FMT_REGION)
        )

    def test_one_entry_per_request_each_with_the_sum_over_its_surface(self):
        entries = [v for v in registry.requested(self.model) if v.name == NAME]
        self.assertEqual([v.surface for v in entries], ["bottom", "side"])
        for entry in entries:
            values = entry.values(self.model, self.state)
            self.assertEqual(list(values), [entry.surface])
            nodes = surface_nodes(self.model, entry.surface)
            np.testing.assert_allclose(values[entry.surface], self.reaction[nodes].sum(axis=0), rtol=1e-14)
        # A node counts once, however many facets of the surface share it.
        self.assertEqual(len(surface_nodes(self.model, "bottom")), 9)

    def test_a_request_without_a_surface_has_no_values(self):
        """FEBio writes the variable for a surface the request builds; a
        request that names none is listed in the dictionary with no data
        (seen in a FEBio 4.13.0 plot file of this input without the
        attribute), and the coverage report says so."""
        for plotfile in self.model.output.all("plotfile"):
            for var in plotfile.all("var"):
                var.attrs.pop("surface", None)
        entries = [v for v in registry.requested(self.model) if v.name == NAME]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].values(self.model, self.state), {})
        rows = [e for e in inspect_model(self.model).entries if e.febio_name == NAME]
        self.assertIn("names", rows[0].note)

    def test_without_reactions_the_variable_is_not_listed(self):
        results = Results()
        results.states.append(StateResult(time=0.0, displacement=np.zeros((len(self.model.mesh.nodes), 3))))
        self.assertNotIn(NAME, [v.name for v, _ in registry.produced(self.model, results)])

    def test_the_coverage_report_lists_it_as_written(self):
        report = inspect_model(self.model)
        rows = [e for e in report.entries if e.febio_name == NAME]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(e.status == "implemented" for e in rows))
        self.assertIn("zero at a fixed component", rows[0].note)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load()
        cls.results = run(build_system(cls.model, device=DEVICE))
        cls.febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")

    def test_the_held_face_carries_the_load(self):
        """The loads are dead loads, so the sum over the held face is the
        applied load at every state, to round-off of the residual the
        solver left (dtol 1e-7 of the input; measured 1e-12)."""
        entry = next(v for v in registry.requested(self.model) if v.surface == "bottom")
        for k, state in enumerate(self.results.states):
            total = entry.values(self.model, state)["bottom"]
            np.testing.assert_allclose(total, 0.1 * k * LOAD, rtol=0, atol=1e-9 * abs(LOAD).max())

    def test_a_fixed_face_sums_to_zero_as_in_febio(self):
        """With `zero displacement` in place of the prescribed zeros, FEBio
        reports no reaction at the face (a fixed component has no equation,
        and its nodal load stays zero), and neither does the run path:
        seen in a FEBio 4.13.0 run of the input so changed."""
        _, model = load()
        held = [r for r in model.boundary if r.type == "prescribed displacement"]
        for r in held[1:]:
            model.boundary.remove(r)
        fixed = held[0]
        fixed.attrs["type"] = "zero displacement"
        fixed.children = []
        for d in "xyz":
            fixed.set(f"{d}_dof", 1)
        results = run(build_system(model, device=DEVICE))
        entry = next(v for v in registry.requested(model) if v.surface == "bottom")
        np.testing.assert_array_equal(entry.values(model, results.states[-1])["bottom"], 0.0)

    def test_agrees_with_febio_plot_file(self):
        """Both surfaces at every state against FEBio's plot file (4.13.0 at
        e4df3f8), which is in single precision: to 2e-6 of the largest
        component of the load."""
        mine = plot_file_from_results(self.model, self.results)
        self.assertEqual(
            [i.name for i in mine.dictionary["surface"]], [i.name for i in self.febio.dictionary["surface"]]
        )
        self.assertEqual(len(mine.states), len(self.febio.states))
        for k in range(len(mine.states)):
            ours, theirs = surface_values(mine, k), surface_values(self.febio, k)
            self.assertEqual(sorted(ours), ["bottom", "side"])
            self.assertEqual(sorted(theirs), ["bottom", "side"])
            for name in ours:
                np.testing.assert_allclose(ours[name], theirs[name], rtol=0, atol=2e-6 * abs(LOAD).max())

    def test_agrees_with_the_sums_of_febio_logged_reactions(self):
        """The same sums from the nodal reactions of FEBio's log, in double
        precision: to 1e-9 of the largest component (the two solutions agree
        to the convergence tolerance, far inside that)."""
        rec = next(r for r in self.ref["records"] if r["data"] == ["Rx", "Ry", "Rz"])
        logged = np.array(rec["values"])  # (states, nodes, 3), nodes in id order
        order = self.model.mesh.node_index(rec["items"])
        for entry in (v for v in registry.requested(self.model) if v.name == NAME):
            nodes = surface_nodes(self.model, entry.surface)
            rows = np.flatnonzero(np.isin(order, nodes))
            for k, state in enumerate(self.results.states):
                expected = logged[k][rows].sum(axis=0)
                np.testing.assert_allclose(
                    entry.values(self.model, state)[entry.surface], expected, rtol=0, atol=1e-9 * abs(LOAD).max()
                )
        self.assertGreater(abs(logged[-1]).max(), 1e-3)

    def test_written_file_reads_back(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "out.xplt"
            write_xplt(self.model, self.results, path)
            back = surface_values(read_xplt(path))
        np.testing.assert_allclose(back["bottom"], LOAD, rtol=0, atol=2e-6 * abs(LOAD).max())
        self.assertEqual(sorted(back), ["bottom", "side"])


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
