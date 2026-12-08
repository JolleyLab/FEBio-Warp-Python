"""The output registry: FEBio's plot variable names, their types, and that
the plot file writer and the coverage report read one table.

TEMPLATE (output registry, November 2026). What is covered:

    FEBio       the dictionary of FEBio's own plot file for
                `vo_fold_with_chords` of references/small_problems (FEBio
                4.13.0, source build at e4df3f8): every registered name has
                the dictionary section, type and storage format FEBio wrote
    writer      a registered variable is written from its producer, in the
                order of the input; a name without a producer is left out
    coverage    the same name is "not written" in the coverage report, and
                the model stays runnable

No test here needs a device: the registry, the writer and the coverage
report work on the host.
"""

import pathlib
import unittest

import numpy as np

from febio_warp.compiled import inspect
from febio_warp.coverage import IMPLEMENTED, NOT_WRITTEN
from febio_warp.io import read_feb, read_xplt
from febio_warp.io.xplt import plot_file_from_results
from febio_warp.model import Record
from febio_warp.output import registry
from febio_warp.results import Results, StateResult

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "vo_fold_with_chords"


# Registered names the fold case does not request: the truss case and the
# beam case have them.
NOT_IN_THE_FOLD_CASE = (
    "truss stretch",
    "surface reaction force",
    "rotation",
    "nodal acceleration",
    "beam stress",
    "beam stress couple",
    "beam strain",
    "beam curvature",
    "element strain energy",
    # The mini clip's (ou_clip_a).
    "contact traction",
    # The sliding-elastic patch's (se_plot_patch_to_target).
    "contact force",
    "rigid position",
    "rigid velocity",
    "rigid acceleration",
    "rigid angular position",
    "rigid angular velocity",
    "rigid angular acceleration",
    "Euler angle",
    "rigid rotation vector",
    "rigid force",
    "rigid torque",
    "velocity",
    "acceleration",
    "strain energy density",
)


def one_state(model):
    """A Results with one state of zeros: enough for the writer's layout."""
    return Results(states=[StateResult(time=0.0, displacement=np.zeros((len(model.mesh.nodes), 3)))])


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        cls.febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")

    def test_types_and_formats_are_those_of_febio_plot_file(self):
        # Integers that FEBio wrote: compared exactly.
        # The fold case, the truss case for `truss stretch`, the held block
        # for `surface reaction force`, and the beam cases for `rotation`,
        # the beam variables and `nodal acceleration`, and a shell element for
        # `element strain energy`, the mini clip for the rigid body
        # variables and `contact traction`, and a hex8 in a dynamic step for
        # the element `velocity`, `acceleration` and `strain energy density`
        # (FEBio develop's files), and the sliding-elastic patch for
        # `contact force`.
        seen = set()
        for febio in (
            self.febio,
            read_xplt(CASES / "febio" / "ch_truss_chords.xplt"),
            read_xplt(CASES / "febio" / "bk_surface_reaction_force.xplt"),
            read_xplt(CASES / "febio" / "bm_cantilever_3d.xplt"),
            read_xplt(CASES / "febio" / "bm_spun_arm.xplt"),
            read_xplt(CASES / "febio" / "en_pressure_quad4.xplt"),
            # The rigid body variables and `contact traction` (FEBio develop).
            read_xplt(CASES / "febio_dev" / "ou_clip_a.xplt"),
            read_xplt(CASES / "febio_dev" / "oe_block_rhoi05.xplt"),
            read_xplt(CASES / "febio" / "se_plot_patch_to_target.xplt"),
        ):
            for category, items in febio.dictionary.items():
                for item in items:
                    variable = registry.plot_variable(item.name)
                    if variable is None:
                        continue
                    seen.add(item.name)
                    with self.subTest(variable=item.name):
                        self.assertEqual(variable.category, category)
                        self.assertEqual(variable.type, item.type)
                        self.assertEqual(variable.fmt, item.fmt)
        # The inputs request every registered name, so none goes unchecked.
        self.assertEqual(seen, set(registry.PLOT_VARIABLES))

    def test_writer_takes_its_variables_from_the_registry(self):
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        plot = next(c for c in model.output.children if c.tag == "plotfile")
        plot.children.insert(1, Record("var", attrs={"type": "node number"}))
        results = one_state(model)
        before = [i.name for i in plot_file_from_results(model, results).dictionary["nodal"]]
        self.assertNotIn("node number", before)
        # A producer registered under the name is all the writer needs.
        numbers = lambda m, s: np.arange(len(m.mesh.nodes), dtype=float)
        registry.register(
            registry.PlotVariable("node number", "none", "nodal", registry.PLT_FLOAT, registry.FMT_NODE, numbers)
        )
        try:
            pf = plot_file_from_results(model, results)
            names = [i.name for i in pf.dictionary["nodal"]]
            # In the order of the input: after displacement, before the rest.
            self.assertEqual(names[:2], ["displacement", "node number"])
            np.testing.assert_array_equal(pf.states[0].data["nodal"][1][0], np.arange(len(model.mesh.nodes)))
        finally:
            del registry.PLOT_VARIABLES["node number"]

    def test_variable_without_data_is_not_listed(self):
        # A Results built by hand holds no reaction forces, which the input
        # requests. The file must not list a variable it has no data for: it
        # did, and reading it back raised KeyError.
        import tempfile

        from febio_warp.io import write_vtkhdf, write_xplt

        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        results = one_state(model)
        self.assertIn("reaction forces", model.plot_variables())
        self.assertIsNone(results.states[0].reaction_force)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "out.xplt"
            write_xplt(model, results, path)
            written = read_xplt(path)
            names = [i.name for i in written.dictionary["nodal"]]
            self.assertEqual(names, ["displacement", "nodal velocity"])
            for name in names:
                self.assertEqual(written.variable(name).shape, (1, len(model.mesh.nodes), 3))
            try:
                import h5py
            except ImportError:
                self.skipTest("h5py is not installed")
            write_vtkhdf(model, results, pathlib.Path(tmp) / "out.vtkhdf")
            with h5py.File(pathlib.Path(tmp) / "out.vtkhdf") as f:
                held = set(f["VTKHDF/PointData"]) | set(f["VTKHDF/CellData"])
                self.assertEqual(set(f["VTKHDF/Steps/PointDataOffsets"]), set(f["VTKHDF/PointData"]))
                self.assertEqual(set(f["VTKHDF/Steps/CellDataOffsets"]), set(f["VTKHDF/CellData"]))
        self.assertIn("displacement", held)
        self.assertNotIn("reaction forces", held)
        # One number per surface has no cell to be on.
        self.assertIn("contact area", model.plot_variables())
        self.assertNotIn("contact area", held)

    def test_unknown_name_is_reported_and_the_model_stays_runnable(self):
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        plot = next(c for c in model.output.children if c.tag == "plotfile")
        plot.children.append(Record("var", attrs={"type": "no such variable"}))
        rows = {e.febio_name: e.status for e in inspect(model).entries if e.category == "plot variable"}
        self.assertEqual(rows["no such variable"], NOT_WRITTEN)
        self.assertEqual(rows["displacement"], IMPLEMENTED)
        for name in registry.PLOT_VARIABLES:
            if name not in NOT_IN_THE_FOLD_CASE:  # not requested by this input
                self.assertEqual(rows[name], IMPLEMENTED, name)
        pf = plot_file_from_results(model, one_state(model))
        written = [i.name for items in pf.dictionary.values() for i in items]
        self.assertNotIn("no such variable", written)


if __name__ == "__main__":
    unittest.main()
