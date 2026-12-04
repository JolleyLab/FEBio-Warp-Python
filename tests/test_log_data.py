"""Log data: FEBio's <logfile> records, written as FEBio writes them.

TEMPLATE (output registry, November 2026). What is covered:

    format      a row as FEBio prints it: 12 significant digits, the
                delimiter, and the `format` attribute with its 6 digits
                (closed-form strings, no device)
    names       the element values only the log asks for: principal values
                by FEBio's closed form against a library eigenvalue
                routine, and the right stretch U against U U = C
    records     the records of an input resolved against its model; a name
                without a producer leaves its record "not written" in the
                coverage report and out of the files
    FEBio       `vo_fold_with_chords` of references/small_problems, whose
                Output section is that of the open mitral closure input:
                the four data files and the log records against the files
                and the log FEBio 4.13.0 (source build at e4df3f8) wrote,
                compared as parsed values; and the logs stored for other
                small cases (trusses, sliding-elastic, two analysis steps,
                a dynamic step), which use node_data and element_data names
                beyond the closure's

Tolerances. FEBio's log has 12 significant digits. The two codes converge
their Newton iterations separately, so values agree to the convergence
tolerance and not to the last digit: a value is compared at 5e-7 of the
largest value of its column over the run (measured: 3e-8 or less on
`vo_fold_with_chords`, 1.2e-7 on the stresses of `sh_two_step_pressure`).
Item numbers, step numbers and headings are compared exactly: they are
integers and text.
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import IMPLEMENTED, NOT_WRITTEN
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.output.logdata import (
    LogRecord,
    exact_eigen,
    log_records,
    read_data_file,
    read_log_records,
    record_text,
    right_stretch,
    write_logfile,
)
from febio_warp.results import Results

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "vo_fold_with_chords"
#: Of the largest value of a column over the run; see the module docstring.
LOG_RTOL = 5e-7


def assert_columns(test, ours, febio, what):
    """(states, items, names) values against FEBio's, column by column."""
    ours, febio = np.asarray(ours), np.asarray(febio)
    test.assertEqual(ours.shape, febio.shape, what)
    # A column that is zero but for round-off (a shear stress in a uniaxial
    # state, a reaction at a free component) holds the round-off of the
    # other columns, 1e-10 of them or less in both codes: it is given a
    # floor of 1e-9 of the largest value of the record.
    floor = 1e-9 * float(np.abs(febio).max())
    for j in range(febio.shape[-1]):
        scale = float(np.abs(febio[..., j]).max())
        np.testing.assert_allclose(
            ours[..., j], febio[..., j], rtol=0.0, atol=LOG_RTOL * scale + floor, err_msg=f"{what}, column {j}"
        )


class FormatTests(unittest.TestCase):
    """Rows as DataRecord::printToString and printToFormatString print them."""

    def record(self, **kw):
        return LogRecord(number=1, kind="node_data", names=["ux", "uy"], title="ux;uy", items=np.array([7, 12]), **kw)

    def test_twelve_digits_and_the_delimiter(self):
        values = np.array([[1.0 / 3.0, -2.5e-7], [123456789.123456, 0.0]])
        self.assertEqual(record_text(self.record(), values), "7 0.333333333333 -2.5e-07\n12 123456789.123 0\n")
        self.assertEqual(record_text(self.record(delim=","), values[:1]), "7,0.333333333333,-2.5e-07\n")

    def test_format_attribute_prints_six_digits(self):
        values = np.array([[1.0 / 3.0, 2.0], [1e-9, 123456789.0]])
        text = record_text(self.record(format="node %i (row %l):%t%g and %g"), values)
        self.assertEqual(text, "node 7 (row 1):\t0.333333 and 2\nnode 12 (row 2):\t1e-09 and 1.23457e+08\n")


class DerivedValueTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=(50, 3, 3))
        self.symmetric = 0.5 * (a + np.swapaxes(a, 1, 2))

    def test_exact_eigen_is_the_eigenvalues_in_descending_order(self):
        ours = exact_eigen(self.symmetric)
        library = np.linalg.eigvalsh(self.symmetric)[:, ::-1]
        # The closed form loses digits through an arcsine: 1e-8, not 1e-15.
        np.testing.assert_allclose(ours, library, rtol=0.0, atol=1e-8)
        # A multiple of the identity: FEBio returns the diagonal.
        np.testing.assert_array_equal(exact_eigen(2.5 * np.eye(3)), [2.5, 2.5, 2.5])

    def test_right_stretch_squares_to_c(self):
        strain = 0.05 * self.symmetric
        U = right_stretch(strain)
        np.testing.assert_allclose(U @ U, 2.0 * strain + np.eye(3), rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(U, np.swapaxes(U, 1, 2), rtol=0.0, atol=1e-14)
        # No strain: U is the identity, so Ux = Uy = Uz = 1, as FEBio's
        # files have them at time zero.
        np.testing.assert_allclose(right_stretch(np.zeros((3, 3))), np.eye(3), rtol=0.0, atol=1e-15)


class RecordTests(unittest.TestCase):
    def test_records_of_the_closure_output_section_resolve(self):
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        records = log_records(model)
        self.assertEqual([r.problem for r in records], [""] * len(records))
        upper = records[0]
        self.assertEqual(
            (upper.kind, upper.file, upper.names), ("element_data", "vo_upper.csv", ["Ux", "Uy", "Uz", "s1", "E1"])
        )
        np.testing.assert_array_equal(upper.items, model.mesh.element_sets["upper"])
        # Every element, the three springs included, numbered on from 54.
        everything = next(r for r in records if r.names[0] == "J")
        np.testing.assert_array_equal(everything.items, np.arange(1, 58))
        self.assertEqual(everything.where[-1], ("chord_b", 1))
        # A discrete set is an element set.
        chord = next(r for r in records if r.names == ["discrete element force"])
        np.testing.assert_array_equal(chord.items, [55])
        rows = [e for e in inspect_model(model).entries if e.category == "output"]
        self.assertEqual(len(rows), len(records))
        for e in rows:
            self.assertEqual(e.status, IMPLEMENTED, e.note)

    def test_unknown_name_leaves_the_record_out_and_the_model_runnable(self):
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        logfile = model.output.child("logfile")
        logfile.children.append(Record("element_data", {"data": "sx;no such variable", "file": "none.csv"}))
        logfile.children.append(Record("rigid_body_data", {"data": "x"}))
        records = log_records(model)
        self.assertIn("no such variable", records[-2].problem)
        self.assertTrue(records[-1].problem)
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        rows = [e for e in report.entries if e.category == "output"]
        self.assertEqual([e.status for e in rows[-2:]], [NOT_WRITTEN, NOT_WRITTEN])
        self.assertEqual({e.status for e in rows[:-2]}, {IMPLEMENTED})


class ClosureOutputSectionTests(unittest.TestCase):
    """The data files and the log of `vo_fold_with_chords` against FEBio's."""

    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
        cls.model = read_feb(CASES / cls.ref["input"])
        cls.results = run(build_system(cls.model, device=DEVICE, contact="febio-4.13"))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = pathlib.Path(cls.tmp.name)
        cls.written = write_logfile(cls.model, cls.results, cls.folder / f"{CASE}.log")
        cls.febio_files = CASES / "febio" / f"{CASE}.files"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_files_are_named_as_the_records_name_them(self):
        names = sorted(p.name for p in self.written)
        self.assertEqual(names, sorted([f"{CASE}.log"] + [p.name for p in self.febio_files.iterdir()]))

    def test_data_files_against_febio_files(self):
        for name in ("vo_upper.csv", "vo_lower.csv", "vo_contact.csv", "vo_contactarea.csv"):
            with self.subTest(file=name):
                ours = read_data_file(self.folder / name)
                febio = read_data_file(self.febio_files / name)
                self.assertEqual(len(ours), len(febio))
                # Step numbers and the Data heading: exact.
                self.assertEqual(
                    [(s, title) for s, _, title, _, _ in ours], [(s, title) for s, _, title, _, _ in febio]
                )
                # Times are printed at 9 digits by both.
                np.testing.assert_allclose([t for _, t, *_ in ours], [t for _, t, *_ in febio], rtol=1e-8)
                for a, b in zip(ours, febio):
                    np.testing.assert_array_equal(a[3], b[3])  # item numbers
                self.assertGreater(float(np.abs(febio[-1][4]).max()), 0.0)
                assert_columns(self, [a[4] for a in ours], [b[4] for b in febio], name)

    def test_headings_of_a_data_file_are_febio_text(self):
        ours = (self.folder / "vo_contactarea.csv").read_text().splitlines()
        febio = (self.febio_files / "vo_contactarea.csv").read_text().splitlines()
        # The three comment lines of the first two states ("*Step  = 0",
        # "*Time  = 0.0333333", "*Data  = ..."): the labels and the names
        # as text, the time as a number.
        for k in (0, 2, 4, 6):
            self.assertEqual(ours[k], febio[k])
        for k in (1, 5):
            (label, mine), (label_febio, theirs) = (line.split("=") for line in (ours[k], febio[k]))
            self.assertEqual(label, label_febio)
            np.testing.assert_allclose(float(mine), float(theirs), rtol=1e-8)

    def test_format_attribute_file_against_febio(self):
        # Six digits per value, so the text is compared after parsing.
        parse = lambda path: [
            [float(x) for x in line.replace("node", "").replace(":", "").split()]
            for line in path.read_text().splitlines()
            if line.startswith("node")
        ]
        ours, febio = parse(self.folder / "vo_format.txt"), parse(self.febio_files / "vo_format.txt")
        self.assertEqual(len(ours), len(febio))
        self.assertTrue(
            (self.folder / "vo_format.txt")
            .read_text()
            .startswith("*Step  = 0\n*Time  = 0\n*Data  = ux;uy;uz\nnode 1: 0 0 0\n")
        )
        np.testing.assert_allclose(np.array(ours), np.array(febio), rtol=0.0, atol=2e-6 * 1.8)

    def test_log_records_against_febio_log(self):
        ours = {r["number"]: r for r in read_log_records(self.folder / f"{CASE}.log")}
        in_log = [r for r in log_records(self.model) if not r.file]
        self.assertEqual(len(in_log), len(self.ref["records"]))
        for record, febio in zip(in_log, self.ref["records"]):
            with self.subTest(data=";".join(febio["data"])[:40]):
                mine = ours[record.number]
                self.assertEqual(mine["data"], febio["data"])
                self.assertEqual(mine["items"], febio["items"])
                np.testing.assert_allclose(mine["times"], febio["times"], rtol=1e-8)
                assert_columns(self, mine["values"], febio["values"], ";".join(febio["data"]))


class StoredLogTests(unittest.TestCase):
    """The logs stored for other small cases, written here and compared as
    parsed values. A record whose names are not all produced is left out
    and must be reported as such; the others must agree."""

    def compare(self, case, expect_not_written=0, **choices):
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        model = read_feb(CASES / ref["input"])
        results = run(build_system(model, device=DEVICE, **choices))
        with tempfile.TemporaryDirectory() as tmp:
            write_logfile(model, results, pathlib.Path(tmp) / "out.log")
            text = (pathlib.Path(tmp) / "out.log").read_text()
        ours = {r["number"]: r for r in read_log_records(text)}
        records = log_records(model)
        self.assertEqual(len(records), len(ref["records"]))
        self.assertEqual(sum(1 for r in records if r.problem), expect_not_written)
        compared = 0
        for record, febio in zip(records, ref["records"]):
            if record.problem:
                self.assertNotIn(record.number, ours)
                continue
            mine = ours[record.number]
            self.assertEqual(mine["data"], febio["data"])
            self.assertEqual(mine["items"], febio["items"])
            np.testing.assert_allclose(mine["times"], febio["times"], rtol=1e-8)
            assert_columns(self, mine["values"], febio["values"], f"{case}: {';'.join(febio['data'])}")
            compared += 1
        self.assertGreater(compared, 0)
        return text

    def test_truss_chords(self):
        # node_data ux..uz and Rx..Rz, element_data sx..sxz.
        self.compare("ch_truss_chords")

    def test_sliding_elastic_patch(self):
        # face_data of a sliding-elastic interface, from time zero on, and
        # element_data Ex..Exz, E1..E3.
        self.compare("se_patch_to_target")

    def test_two_analysis_steps_number_their_records_as_febio(self):
        text = self.compare("bk_two_step_fix")
        # FEBio counts the time steps of each analysis step from 1 again
        # (FEAnalysis::m_ntimesteps). Read from the log FEBio 4.13.0 wrote
        # for this input: the record at time 1.3 is "Step = 3" and the
        # last, at time 3, "Step = 20".
        heads = [
            (int(r["steps"][k]), r["times"][k]) for r in read_log_records(text)[:1] for k in range(len(r["times"]))
        ]
        self.assertEqual(heads[0], (0, 0.0))
        self.assertIn((3, 1.3), heads)
        self.assertEqual(heads[-1], (20, 3.0))
        self.assertLess(max(s for s, _ in heads), len(heads) - 1)

    @comprehensive_tier("a dynamic step with velocities and 201 states, and the spring cases; a few seconds")
    def test_dynamic_step_and_springs(self):
        # node_data vz.
        self.compare("bk_mass_damping")
        # element_data discrete element elongation and force, one record per
        # spring type.
        self.compare("ch_spring_chords")


class CommandLineTests(unittest.TestCase):
    def test_run_writes_the_log_file_and_the_data_files_beside_the_plot_file(self):
        import contextlib
        import io

        from febio_warp.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "result.xplt"
            argv = ["run", str(CASES / "inputs" / f"{CASE}.feb"), "-o", str(out), "--device", DEVICE, "--febio"]
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(main(argv), 0)
            names = sorted(p.name for p in pathlib.Path(tmp).iterdir())
            # The log file takes the name of the plot file, as FEBio's takes
            # the name of the input; the data files keep the names the
            # records give them.
            self.assertEqual(
                names,
                [
                    "result.log",
                    "result.xplt",
                    "vo_contact.csv",
                    "vo_contactarea.csv",
                    "vo_format.txt",
                    "vo_lower.csv",
                    "vo_upper.csv",
                ],
            )
            self.assertIn("result.log", printed.getvalue())
            self.assertIn("Data Record #5", (pathlib.Path(tmp) / "result.log").read_text())

    def test_log_of_febio_in_the_way_is_kept_unless_asked(self):
        import contextlib
        import io

        from febio_warp.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            # FEBio was run here: its log has the name ours would take.
            folder = pathlib.Path(tmp) / "febio_run"
            folder.mkdir()
            (folder / "result.log").write_text(" F E B i o\n the log of FEBio\n")
            argv = ["run", str(CASES / "inputs" / f"{CASE}.feb"), "--device", DEVICE, "--febio"]
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(main([*argv, "-o", str(folder / "result.xplt")]), 0)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["result.log", "result.xplt"])
            self.assertIn("the log of FEBio", (folder / "result.log").read_text())
            self.assertIn("--overwrite-log", printed.getvalue())
            # With the option, and into a folder that does not exist yet.
            (pathlib.Path(tmp) / "new").mkdir()
            (pathlib.Path(tmp) / "new" / "result.log").write_text("the log of FEBio\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main([*argv, "-o", str(pathlib.Path(tmp) / "new" / "result.xplt"), "--overwrite-log"]), 0
                )
                self.assertEqual(main([*argv, "-o", str(pathlib.Path(tmp) / "made" / "by" / "run.xplt")]), 0)
            self.assertIn("Data Record #5", (pathlib.Path(tmp) / "new" / "result.log").read_text())
            self.assertTrue((pathlib.Path(tmp) / "made" / "by" / "vo_upper.csv").is_file())


class LogFilePathTests(unittest.TestCase):
    """Where the log data goes: nowhere but the folder of the log file."""

    def setUp(self):
        self.model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        logfile = next(c for c in self.model.output.children if c.tag == "logfile")
        self.with_file = [c for c in logfile.children if "file" in c.attrs]

    def test_names_that_leave_the_folder_are_reduced_to_their_last_part(self):
        from febio_warp.output.logdata import log_file_targets

        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp) / "out"
            self.with_file[0].attrs["file"] = str(pathlib.Path(tmp) / "elsewhere" / "absolute.csv")
            self.with_file[1].attrs["file"] = "../../climbs.csv"
            self.with_file[2].attrs["file"] = "sub/kept.csv"
            targets = log_file_targets(self.model, folder / "run.log")
            self.assertEqual(targets["log"], folder / "run.log")
            data = [targets[r.number] for r in log_records(self.model) if r.file][:4]
            self.assertEqual(
                data,
                [
                    folder / "absolute.csv",
                    folder / "climbs.csv",
                    folder / "sub" / "kept.csv",
                    folder / "vo_contactarea.csv",
                ],
            )
            # Written there, with the folders made, and nowhere else.
            written = write_logfile(self.model, Results(states=[]), folder / "run.log")
            self.assertEqual(written[1:4], data[:3])
            self.assertEqual(sorted(p.name for p in pathlib.Path(tmp).iterdir()), ["out"])

    def test_a_log_not_written_here_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = pathlib.Path(tmp) / "run.log"
            log.write_text("the log of FEBio\n")
            with self.assertRaises(FileExistsError):
                write_logfile(self.model, Results(states=[]), log)
            self.assertEqual(sorted(p.name for p in pathlib.Path(tmp).iterdir()), ["run.log"])
            self.assertEqual(log.read_text(), "the log of FEBio\n")
            # Asked for, it is; and a log of ours is replaced without asking.
            write_logfile(self.model, Results(states=[]), log, overwrite=True)
            write_logfile(self.model, Results(states=[]), log)
            self.assertNotIn("the log of FEBio", log.read_text())


if __name__ == "__main__":
    unittest.main()
