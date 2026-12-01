"""The open mitral input through the first leaflet contact, as a smoke test.

The input is references/febio/originals/cardiofem/valve_pressurization/
mitral_p2prolapse.feb (FEBio model repository, project 134): 7,200 quad4
shells of isotropic Lee-Sacks, 100 chord springs, a pressure ramp, mass
damping and leaflet self-contact by the contact potential, dynamic. The whole
closure against FEBio's stored stresses and contact area is
examples/valve/mitral_closure.py, which takes a minute or more and is run by
hand; what was measured there is in docs/design/contact_in_run.md.

This test runs the same model to time 0.0045 of 0.02, which is past the time
the leaflets first meet (0.003), with the defaults of a run and the cuDSS
solver, and compares a few numbers of the run with the values stored below.
The defaults follow the input's Newton strategy, BFGS with max_ups 10, and
the input's `tangent_scale`. The contact form is the smooth one, asked for by
name (contact="smooth"): the input names a `contact potential`, which a run
gives FEBio's law since December 1, 2026, and the stored values are of the
smooth form. The input sets
`tangent_scale` to 10, which costs iterations; the test sets it to 1 in the
model, as Steve Maas recommends for a model of one's own (issue 70), and
with 1 FEBio's tangent is the exact one. It is a check that
nothing changed, not a comparison with FEBio: the stored values are this
code's own, of December 1, 2026, on a Quadro RTX 8000 (three runs gave the
same counts and the same norm to 12 digits). Until that day the default was
full Newton, which took the same 66 time steps in 211 iterations. Following
the note on tolerances in CONTRIBUTING, the counts carry an allowance and
the solution a tolerance well above round-off, since a change of one
iteration in a long run with contact moves both.

Needs a CUDA device with nvmath-python and CuPy (the "cudss" linear solver;
with the host solver the same run takes four minutes); skipped otherwise.
"""

import importlib.util
import pathlib
import unittest

import numpy as np
from support import DEVICE, full_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

ROOT = pathlib.Path(__file__).resolve().parents[1]
MITRAL = ROOT / "references/febio/originals/cardiofem/valve_pressurization/mitral_p2prolapse.feb"
HAVE = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None

# Asked time steps of 1e-4: the run ends at time 0.0045.
TIME_STEPS = 45
# Stored values of the run (see the module docstring) and what each may move by.
STORED = dict(
    states=(66, 3),  # time steps taken by the automatic time stepper; allowance
    iterations=(456, 25),  # iterations in all, most of them quasi-Newton updates; allowance
    onset=(0.00303, 2e-4),  # time of the first state with a contact area; allowance
    area=(71.0244, 0.02),  # reference contact area at the end (reference areas, both surfaces); relative tolerance
    norm=(762.544967368, 1e-4),  # norm of the displacements at the end; relative tolerance
)


@unittest.skipUnless(HAVE and DEVICE.startswith("cuda"), "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N")
class FirstContactOfTheOpenMitralInput(unittest.TestCase):
    @full_tier("the open mitral input to its first leaflet contact with cuDSS; about 20 s on a GPU")
    def test_run_to_first_contact_is_unchanged(self):
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.io import read_feb

        model = read_feb(MITRAL)
        model.steps[0].control.set("time_steps", TIME_STEPS)
        (leaflet,) = [m for m in model.materials if m.params.get("tangent_scale") is not None]
        leaflet.params.set("tangent_scale", 1)  # 10 in the input; see the module docstring
        system = build_system(model, device=DEVICE, contact="smooth")
        self.assertEqual(system.choices["material_tangent"], "febio")
        results = run(system, linear_solver="cudss")

        times = np.asarray(results.times)
        self.assertAlmostEqual(times[-1], TIME_STEPS * 1e-4, delta=1e-9)
        (interface,) = results.states[-1].contact
        area = np.array([s.contact[interface]["reference contact area"] for s in results.states])
        self.assertEqual(area[0], 0.0)  # the leaflets start apart
        self.assertGreater(area[-1], 0.0)

        value, allowance = STORED["states"]
        self.assertLessEqual(abs(len(times) - 1 - value), allowance)
        value, allowance = STORED["iterations"]
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - value), allowance)
        value, allowance = STORED["onset"]
        self.assertLessEqual(abs(times[int(np.argmax(area > 0))] - value), allowance)
        value, tolerance = STORED["area"]
        self.assertLess(abs(area[-1] - value) / value, tolerance)
        value, tolerance = STORED["norm"]
        self.assertLess(abs(np.linalg.norm(results.states[-1].displacement) - value) / value, tolerance)


if __name__ == "__main__":
    unittest.main()
