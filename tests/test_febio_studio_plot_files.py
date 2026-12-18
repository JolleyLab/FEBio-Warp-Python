"""Plot files written here, loaded by FEBio Studio's own reader.

The writer (`febio_warp.io.write_xplt`) follows FEBio's writer source and is
otherwise tested against this repository's reader, which shows only that the
two agree with each other. These tests load the files with the reader of
FEBio Studio itself, through its Python module `fbs`
(`post.ReadPlotFile`, the same `xpltFileReader` as the FEBio Studio window),
and compare what it sees with what it sees in FEBio's plot file for the same
input: mesh, parts, materials, sets, states, data fields and every value.

They need the `fbs` module, which is built beside the repository
(`tools/build_fbs.sh`) and found through `FEBIO_WARP_FBS_MODULE`; without it
every test here is skipped with the reason. See `tests/studio_support.py`.

What this does not show: that the FEBio Studio window draws the model. That
is a check by a person (docs/design/model.md, "Results in FEBio Studio").

Tolerance. A plot file holds single precision. For the inputs below FEBio and
FEBio-Warp converge well below that, and on CPU every value FEBio Studio
evaluates came out equal bit for bit, except stress in the initial state
(FEBio writes 0, FEBio-Warp writes round-off of about 1e-16). The tolerance is
not that sharp, because a float that comes out of a solve may move in its last
digits between devices and runs: rtol 1e-5 is some tens of units of single
precision round-off (1.2e-7), which also covers the components FEBio Studio
derives (principal values, invariants); atol 1e-7 is for values that are zero
in one file and round-off in the other, against values of order 0.01 to 1.

FEBio references: FEBio 4.13.0, the builds named in the README of each
reference folder. FEBio Studio: the commit in `tests/studio_support.py`.
"""

import contextlib
import io
import os
import struct
import tempfile
import unittest

from studio_support import (
    FBS_SKIP_REASON,
    HAVE_FBS,
    assert_loads_in_studio,
    assert_same_in_studio,
    studio_view,
)
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.io.xplt import PLT_DIC_ITEM_TYPE, PLT_NODE_COORDS

REFERENCES = os.path.join(os.path.dirname(__file__), "..", "references")
SINGLE = os.path.join(REFERENCES, "single_element")
SMALL = os.path.join(REFERENCES, "small_meshes")

RTOL = 1e-5
ATOL = 1e-7

# (folder, input name, what it adds for FEBio Studio's reader). Each has
# FEBio's plot file in the folder's febio/ directory.
SAMPLES = [
    (SINGLE, "hex8_neo_hookean", "one hex8, one material, node and element data"),
    (SINGLE, "quad4_shell_neo_hookean", "one quad4 shell"),
    (SINGLE, "hex8_pressure", "a surface from a pressure load"),
    (SINGLE, "hex8_pressure_autostep", "states at the times of the automatic time stepper"),
    (SMALL, "tet4_block", "tet4"),
    (SMALL, "hex_block", "several hex8 sharing nodes"),
    (SMALL, "shell_patch", "several shells on a curved surface"),
    (SMALL, "two_material_pressure", "two parts and two materials"),
]
QUICK = ("hex8_neo_hookean", "quad4_shell_neo_hookean", "two_material_pressure")

# Small problems whose plot files hold more than displacement, stress and
# strain (input in inputs/, FEBio's plot file in febio/). They run on the
# path of the FEBio version that wrote the stored file, FEBio 4.13.0
# (--preset febio_4_13), since the default contact form here is not FEBio's.
# Not --febio: since December 3, 2026 that is FEBio develop's contact
# potential, which ends 2e-3 of the largest displacement away from 4.13.0's
# on vo_fold_with_chords (state 27 on), on CPU and GPU alike; with 4.13.0's
# the displacement agrees to 6e-11 on CPU. This test failed every time on
# either device from then until December 17, 2026 (Handoff BG5).
SMALL_PROBLEMS = os.path.join(REFERENCES, "small_problems")
OUTPUT_SAMPLES = [
    ("vo_fold_with_chords", "springs as discrete domains, a contact surface with gap and pressure, shell thickness"),
    ("ch_truss_chords", "truss elements and truss stretch"),
]

try:
    import warp as wp

    from febio_warp.__main__ import main

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def run_to_plot_file(feb, out, *options):
    """Run an input through the command line path on the test device."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = main(["run", feb, "-o", out, "--device", DEVICE, *options])
    if code != 0:
        raise AssertionError(f"FEBio-Warp did not run {feb}: {text.getvalue()[-400:]}")


@unittest.skipUnless(HAVE_FBS, FBS_SKIP_REASON)
class StoredFiles(unittest.TestCase):
    """The two FEBio-Warp plot files kept in the repository for this purpose."""

    def test_stored_plot_files_load_like_febio_s(self):
        for name in ("hex8_neo_hookean", "quad4_shell_neo_hookean"):
            with self.subTest(name):
                ours = os.path.join(SINGLE, "febio_warp", name + "_warp.xplt")
                assert_loads_in_studio(ours)
                missing = assert_same_in_studio(os.path.join(SINGLE, "febio", name + ".xplt"), ours, RTOL, ATOL)
                self.assertEqual(missing, [])


@unittest.skipUnless(HAVE_FBS, FBS_SKIP_REASON)
@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class WrittenFiles(unittest.TestCase):
    """Run each sample input, write its plot file, and compare with FEBio's."""

    def check(self, folder, name):
        with tempfile.TemporaryDirectory() as tmp:
            ours = os.path.join(tmp, name + ".xplt")
            run_to_plot_file(os.path.join(folder, name + ".feb"), ours)
            # All of our file is read (against our own reader), and FEBio
            # Studio sees in it what it sees in FEBio's.
            assert_loads_in_studio(ours)
            missing = assert_same_in_studio(os.path.join(folder, "febio", name + ".xplt"), ours, RTOL, ATOL)
        self.assertEqual(missing, [])

    def test_sample_problems_load_like_febio_s(self):
        """One solid, one shell, and one with two parts and materials."""
        for folder, name, covers in SAMPLES:
            if name in QUICK:
                with self.subTest(name, covers=covers):
                    self.check(folder, name)

    @comprehensive_tier("the other five sample problems, about 3 seconds each")
    def test_every_sample_problem_loads_like_febio_s(self):
        for folder, name, covers in SAMPLES:
            if name not in QUICK:
                with self.subTest(name, covers=covers):
                    self.check(folder, name)

    @comprehensive_tier("two small problems with springs, trusses and contact output")
    def test_spring_truss_and_contact_output_loads_like_febio_s(self):
        """The variables beyond displacement, stress and strain: every field
        FEBio Studio finds in FEBio's file it finds here, with the same
        values."""
        for name, covers in OUTPUT_SAMPLES:
            with self.subTest(name, covers=covers), tempfile.TemporaryDirectory() as tmp:
                ours = os.path.join(tmp, name + ".xplt")
                run_to_plot_file(os.path.join(SMALL_PROBLEMS, "inputs", name + ".feb"), ours, "--preset", "febio_4_13")
                assert_loads_in_studio(ours)
                reference = os.path.join(SMALL_PROBLEMS, "febio", name + ".xplt")
                self.assertEqual(assert_same_in_studio(reference, ours, RTOL, ATOL), [])


def _set_u32(data: bytearray, position: int, value: int):
    struct.pack_into("<I", data, position, value)


@unittest.skipUnless(HAVE_FBS, FBS_SKIP_REASON)
class CompareFindsDamage(unittest.TestCase):
    """The compare function passes a good file and names what is wrong with a
    damaged one. Without these, a compare that passed everything would look
    the same as a writer that is right."""

    GOOD = os.path.join(SINGLE, "febio", "hex8_neo_hookean.xplt")

    def damaged(self, tmp, change):
        with open(self.GOOD, "rb") as f:
            data = bytearray(f.read())
        data = change(data)
        path = os.path.join(tmp, "damaged.xplt")
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_a_file_compares_equal_to_itself(self):
        self.assertEqual(assert_same_in_studio(self.GOOD, self.GOOD, rtol=0.0, atol=0.0), [])
        view = assert_loads_in_studio(self.GOOD)
        self.assertEqual((view["states"], len(view["node_ids"]), len(view["element_ids"])), (11, 8, 1))
        self.assertEqual([name for name, _ in view["fields"]][:3], ["displacement", "stress", "Lagrange strain"])

    def test_a_truncated_file_fails_on_its_states(self):
        """FEBio Studio's reader returns the states before the cut and no
        error, so the count is what shows it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = self.damaged(tmp, lambda data: data[:3000])
            self.assertEqual(studio_view(path)["states"], 5)
            with self.assertRaisesRegex(AssertionError, r"states: 11 in .* 5 in"):
                assert_same_in_studio(self.GOOD, path, RTOL, ATOL)

    def test_a_file_that_is_not_a_plot_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.damaged(tmp, lambda data: bytearray(b"not a plot file") + data[15:])
            with self.assertRaisesRegex(AssertionError, "found no states"):
                assert_same_in_studio(self.GOOD, path, RTOL, ATOL)
            with self.assertRaisesRegex(AssertionError, "found no states"):
                assert_loads_in_studio(path)

    def test_a_wrong_chunk_size_fails(self):
        """The node coordinate chunk claims four bytes fewer than it holds."""

        def change(data):
            at = data.index(struct.pack("<I", PLT_NODE_COORDS)) + 4
            _set_u32(data, at, struct.unpack_from("<I", data, at)[0] - 4)
            return data

        with tempfile.TemporaryDirectory() as tmp:
            path = self.damaged(tmp, change)
            with self.assertRaises(AssertionError) as caught:
                assert_same_in_studio(self.GOOD, path, RTOL, ATOL)
            self.assertRegex(str(caught.exception), "found no states|node|states")

    def test_a_wrong_field_type_fails(self):
        """The dictionary says stress is a vector (type 1) where the data is a
        symmetric tensor (type 2)."""

        def change(data):
            # The second variable of the dictionary is stress; its type chunk
            # is (id, size 4, value).
            first = data.index(struct.pack("<II", PLT_DIC_ITEM_TYPE, 4))
            second = data.index(struct.pack("<II", PLT_DIC_ITEM_TYPE, 4), first + 1)
            self.assertEqual(struct.unpack_from("<I", data, second + 8)[0], 2)
            _set_u32(data, second + 8, 1)
            return data

        with tempfile.TemporaryDirectory() as tmp:
            path = self.damaged(tmp, change)
            with self.assertRaises(AssertionError) as caught:
                assert_same_in_studio(self.GOOD, path, RTOL, ATOL)
            # FEBio Studio's reader takes the file, and what follows is not
            # defined: either Evaluate raises (std::bad_cast) or the
            # process ends. Both fail the check and name the file.
            self.assertRegex(str(caught.exception), r"reader did not finish on .*damaged\.xplt")

    def test_a_wrong_value_fails_with_its_place(self):
        """One stress value of the last state changed in the file."""

        def change(data):
            # The last four bytes of the file are the xz component of the last
            # variable (stress) of the one element in the last state.
            value = struct.unpack_from("<f", data, len(data) - 4)[0]
            struct.pack_into("<f", data, len(data) - 4, value + 0.25)
            return data

        with tempfile.TemporaryDirectory() as tmp:
            path = self.damaged(tmp, change)
            with self.assertRaisesRegex(AssertionError, r"'XZ - stress' at .* state 10 \(time 1\)"):
                assert_same_in_studio(self.GOOD, path, RTOL, ATOL)

    def test_a_missing_field_is_reported_apart_from_a_wrong_one(self):
        """A file without stress: a difference by default, and the list of
        what is missing when that is allowed."""
        from febio_warp.io import read_xplt, write_xplt

        with tempfile.TemporaryDirectory() as tmp:
            plot = read_xplt(self.GOOD)
            self.assertEqual([item.name for item in plot.dictionary["domain"]], ["stress"])
            del plot.dictionary["domain"][0]
            for state in plot.states:
                del state.data["domain"][0]
            path = os.path.join(tmp, "fewer.xplt")
            write_xplt(plot, path)
            with self.assertRaisesRegex(AssertionError, r"\['stress', 'pressure'\] are in .* missing from"):
                assert_same_in_studio(self.GOOD, path, RTOL, ATOL)
            missing = assert_same_in_studio(self.GOOD, path, RTOL, ATOL, allow_missing_fields=True)
            # FEBio Studio derives pressure from stress, so both go.
            self.assertEqual(missing, ["stress", "pressure"])
            # The other way round it is a field FEBio does not write.
            with self.assertRaisesRegex(AssertionError, r"\['stress', 'pressure'\] are in .* not in"):
                assert_same_in_studio(path, self.GOOD, RTOL, ATOL, allow_missing_fields=True)


if __name__ == "__main__":
    unittest.main()
