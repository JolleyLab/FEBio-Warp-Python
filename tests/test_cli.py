"""The command line: `python -m febio_warp inspect` and `run`.

Both go through the run path, so an input the run path can run is reported
as runnable and runs from the command line, on the device the tests use.
"""

import contextlib
import io
import os
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

ROOT = os.path.join(os.path.dirname(__file__), "..", "references")
PRESSURE = os.path.join(ROOT, "single_element", "hex8_pressure.feb")
# An input the run path cannot run: the three-field block of the small
# problems with FEBio's secant stress on its domain, which is not built.
# (bk_hgo_three_field served here until the augmented Lagrangian was built.)
_BLOCK = os.path.join(ROOT, "small_problems", "inputs", "bk_three_field_penalty.feb")
_TMP = tempfile.TemporaryDirectory()
NOT_RUNNABLE = os.path.join(_TMP.name, "secant_stress.feb")
with open(_BLOCK) as _f:
    _text = _f.read()
_open = '<SolidDomain name="Part1" mat="m" type="three-field-solid">'
assert _text.count(_open) == 1
with open(NOT_RUNNABLE, "w") as _f:
    _f.write(_text.replace(_open, _open + "\n\t\t\t<secant_stress>1</secant_stress>"))

try:
    import warp as wp

    from febio_warp.__main__ import main

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def call(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class CommandLine(unittest.TestCase):
    def test_inspect_reports_what_the_run_path_can_run(self):
        """Pressure is a load of the run path, so the pressure case is runnable."""
        code, text = call(["inspect", PRESSURE])
        self.assertEqual(code, 0)
        self.assertIn("Verdict: runnable", text)

    def test_info_reports_the_environment(self):
        """`info` names Warp's version and the device the tests run on."""
        code, text = call(["info"])
        self.assertEqual(code, 0)
        self.assertIn(f"warp:          warp-lang {wp.__version__}", text)
        if DEVICE.startswith("cuda"):
            self.assertIn(f"{DEVICE}:", text)

    def test_info_as_json(self):
        import json

        code, text = call(["info", "--json"])
        self.assertEqual(code, 0)
        info = json.loads(text)
        # The distribution's version carries a build tag (+cu12) that __version__ does not.
        self.assertTrue(info["libraries"]["warp"].startswith(f"warp-lang {wp.__version__}"))
        self.assertEqual(len(info["devices"]), wp.get_cuda_device_count())

    def test_inspect_reports_an_input_that_cannot_run(self):
        code, text = call(["inspect", NOT_RUNNABLE])
        self.assertEqual(code, 1)
        self.assertIn("Verdict: not yet runnable", text)

    def test_run_refuses_an_input_that_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "refused.xplt")
            code, text = call(["run", NOT_RUNNABLE, "-o", out, "--device", DEVICE])
            self.assertEqual(code, 1)
            self.assertIn("Verdict: not yet runnable", text)
            self.assertFalse(os.path.exists(out))

    def test_run_says_which_settings_it_uses(self):
        """A run prints the set of settings in use before it starts, and a
        line of its own where the contact model is not FEBio's (Steve Maas,
        issue 70). `--preset febio_warp` is the preset of this code."""
        fold = os.path.join(ROOT, "small_problems", "inputs", "sh_self_contact_fold.feb")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "fold.xplt")
            code, text = call(["run", fold, "-o", out, "--device", DEVICE])
            self.assertEqual(code, 0)
            self.assertIn("Settings of this run: the defaults.", text)
            self.assertNotIn("NOT FEBIO'S MODEL", text)
            code, text = call(["run", fold, "-o", out, "--device", DEVICE, "--preset", "febio_warp"])
            self.assertEqual(code, 0)
            self.assertIn("Settings of this run: preset febio_warp.", text)
            self.assertIn('NOT FEBIO\'S MODEL: contact potential, contact="smooth"', text)
            self.assertIn("NOT FEBIO'S MODEL: contact interface 'self'", text)
            # The fold has no edge contact: the preset keeps FEBio's line search, and says so.
            self.assertIn('Line search in use: "febio" (line_search="edge-contact").', text)
            # A single option beside the preset comes first, and is said.
            code, text = call(
                ["run", fold, "-o", out, "--device", DEVICE, "--preset", "febio_warp", "--contact", "febio-dev"]
            )
            self.assertEqual(code, 0)
            self.assertIn('Settings of this run: preset febio_warp, with contact="febio-dev".', text)
            self.assertNotIn("NOT FEBIO'S MODEL", text)
            code, text = call(["run", fold, "-o", out, "--device", DEVICE, "--febio"])
            self.assertIn("Settings of this run: preset febio.", text)
            self.assertIn('Line search in use: "febio" (line_search="febio").', text)

    def test_run_says_a_model_change_only_where_the_input_has_it(self):
        """`contact` changes the model only through a contact potential: an
        input with none gets no NOT FEBIO'S MODEL line under the preset that
        sets it, and the fold, with one, does (above)."""
        from febio_warp.__main__ import unused_areas
        from febio_warp.io import read_feb

        deploy = os.path.join(ROOT, "small_problems", "inputs", "tv_small_deploy.feb")
        fold = os.path.join(ROOT, "small_problems", "inputs", "sh_self_contact_fold.feb")
        self.assertEqual(unused_areas(read_feb(deploy)), ("contact",))
        # The fold has no beam part: `beams` changes nothing there.
        self.assertEqual(unused_areas(read_feb(fold)), ("edge_contact", "contact_pattern", "beams"))
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "hex8_pressure.xplt")
            code, text = call(["run", PRESSURE, "-o", out, "--device", DEVICE, "--preset", "febio_warp"])
            self.assertEqual(code, 0)
            self.assertIn("Settings of this run: preset febio_warp.", text)
            self.assertNotIn("NOT FEBIO'S MODEL", text)

    def test_run_writes_a_plot_file_that_agrees_with_febio(self):
        from febio_warp.io import read_xplt

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "hex8_pressure.xplt")
            code, _ = call(["run", PRESSURE, "-o", out, "--device", DEVICE])
            self.assertEqual(code, 0)
            ours = read_xplt(out)
        ref = read_xplt(os.path.join(ROOT, "single_element", "febio", "hex8_pressure.xplt"))
        self.assertEqual(len(ours.states), len(ref.states))
        self.assertEqual([i.name for i in ours.dictionary["nodal"]], ["displacement"])
        u = np.asarray(ours.states[-1].data["nodal"][0][0])
        u_ref = np.asarray(ref.states[-1].data["nodal"][0][0])
        # Plot files hold single precision.
        self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
