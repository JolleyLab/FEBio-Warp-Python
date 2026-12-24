# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the FEBio model repository, read from a folder outside this one.

The open application models (https://repo.febio.org/modelRepo) are public
and large, and are not copied here (docs/design/verification.md). These
tests read them from the folder named in FEBIO_MODEL_REPOSITORY, which holds
`project_<number>/` with the files as downloaded, and are skipped without
it or without the file.

Project 153, "Atrioventricular valve chordae branching" (Mangine, Laurence
et al., Annals of Biomedical Engineering 2026, doi
10.1007/s10439-026-04310-7): four FEBio 4.0 inputs of quad4 shell valves
(isotropic Lee-Sacks) held by `linear truss` chords, with pressure, mass
damping, `contact potential` and one dynamic step. They are the inputs that
name part lists: mass damping on the chord parts as
`elem_set="@part_list:Name"` in all four, and in `Patient_Mitral.feb` the
surfaces of the contact pair too (tests/test_part_lists.py,
tests/test_part_list_surfaces.py).

Against FEBio: `Parametric_Mitral.feb`, with FEBio's value in every area of
choice, against references/model_repository (FEBio 4.13.0 from source at
e4df3f8, GCC 11.5, no MKL, skyline, one thread), at the last state. The
comparison is to FEBio's convergence tolerances over 100 dynamic steps with
contact, and between two runs whose time steppers cut the step back at
different steps, not to round-off; the tolerances and what was measured are
at the test. It is in the comprehensive tier, on a GPU with cuDSS only (the linear
solver "cudss-padded"; nvmath-python and CuPy, from the optional `gpu`
extra: tests/README.md, "Optional inputs"), and is skipped without
it. On a Quadro RTX 8000 the run takes about 2.5 minutes. Without
cuDSS the "direct" solve is SciPy's sparse LU on one CPU core and the same
run takes about 18 minutes on that GPU and 34 on CPU (FEBio: 2 hours 42
minutes on one thread), which is why the test does not run that way. It
prints a line every 50 time steps.

A second reference for the same input, from FEBio develop at 32f11dd1 (MKL
Pardiso, 8 threads), is compared with the preset of this code.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import sys
import time
import unittest

import numpy as np
import warp as wp
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO_4_13, FEBIO_WARP
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.loads import mass_damping
from febio_warp.output.logdata import log_records, record_values

wp.config.quiet = True

REPOSITORY = os.environ.get("FEBIO_MODEL_REPOSITORY")
#: cuDSS, from the `gpu` (or `gpu-cu12`) extra; found as in tests/test_cudss_reuse.py.
HAVE_CUDSS = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
REFERENCES = pathlib.Path(__file__).resolve().parents[1] / "references" / "model_repository"
PROJECT_153 = (
    "Parametric_Mitral.feb",
    "Parametric_Tricuspid.feb",
    "Parametric_Annular_Dilation.feb",
    "Patient_Mitral.feb",
)


def compare_with_reference():
    """tools/compare_with_reference.py, whose measures the comparison uses."""
    spec = importlib.util.spec_from_file_location(
        "compare_with_reference", REFERENCES.parents[1] / "tools" / "compare_with_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def project_file(project, name):
    """The path of an input, or a skip of the test that asks for it."""
    if not REPOSITORY:
        raise unittest.SkipTest("set FEBIO_MODEL_REPOSITORY to a folder with the inputs of the FEBio model repository")
    path = pathlib.Path(REPOSITORY) / f"project_{project}" / name
    if not path.exists():
        raise unittest.SkipTest(f"{path} is not there")
    return path


class Project153(unittest.TestCase):
    def test_the_four_inputs_are_runnable(self):
        """The coverage report has nothing to refuse, and the mass damping
        on a part list reaches every chord part."""
        for name in PROJECT_153:
            with self.subTest(input=name):
                model = read_feb(project_file(153, name))
                report = inspect_model(model)
                self.assertEqual([(e.category, e.febio_name, e.note) for e in report.missing()], [])
                (listed,) = [r for r in model.loads if r.attrs.get("elem_set", "").startswith("@part_list:")]
                trusses = [b.name for b in model.mesh.blocks if b.febio_type == "line2"]
                self.assertGreaterEqual(len(trusses), 2)
                self.assertEqual(model.mesh.part_lists[listed.attrs["elem_set"].split(":", 1)[1]], trusses)
                damped = mass_damping.damping_by_part(model)
                for part in trusses:
                    self.assertEqual(damped[part], float(listed.get("C")), part)

    def test_the_contact_surfaces_of_the_patient_input(self):
        """Its surface pair names two part lists of the leaflet part: each
        surface is the leaflet's elements, and the log request for the
        contact area of the first finds it."""
        model = read_feb(project_file(153, "Patient_Mitral.feb"))
        mesh = model.mesh
        names = mesh.surface_pair("ContactPotential1")
        self.assertEqual(names, ("ContactPotential1Primary", "ContactPotential1Secondary"))
        leaflet = mesh.block("Part1")
        for name in names:
            surface = mesh.surfaces[name]
            self.assertEqual(surface.part_list, name)
            np.testing.assert_array_equal(np.array(surface.facets), leaflet.connectivity)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        self.assertTrue(system.report.runnable)

    @comprehensive_tier(
        "Parametric_Mitral of project 153 against FEBio: 100 dynamic steps of 4,820 shells with contact"
    )
    @unittest.skipUnless(
        wp.get_device(DEVICE).is_cuda and HAVE_CUDSS,
        "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N: about 2.5 minutes with cuDSS on a GPU, "
        "18 without it and 34 on CPU",
    )
    def test_parametric_mitral_against_febio(self):
        path = project_file(153, "Parametric_Mitral.feb")
        ref = json.loads((REFERENCES / "project_153_Parametric_Mitral.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref["input_sha256"]:
            self.skipTest(f"{path} is not the file the reference was made from")
        model = read_feb(path)
        # The linear solver. The pattern of the tangent changes as contact
        # pairs come and go, so the tangent is factored by cuDSS on the
        # pattern that only grows ("cudss-padded", solvers/linear/
        # cudss_reuse.py): the analysis is repeated only when a block
        # appears that was never seen, 157 analyses for 1,119 factorizations
        # here. Measured on one Quadro RTX 8000, December 1, 2026: 142 s,
        # against about 18 minutes with "direct" (SciPy's sparse LU on one
        # CPU core), with the same step and iteration counts and the same
        # differences from FEBio to the digits given below
        # (docs/design/verification.md). The test is skipped without cuDSS
        # and does not fall back to "direct".
        solver = "cudss-padded"
        # A line every 50 time steps, so that a long run is seen to move.
        count = {"steps": 0, "iterations": 0}
        start = time.perf_counter()

        def progress(message, *_):
            if message.startswith("converged at time"):
                count["steps"] += 1
                count["iterations"] += int(message.split()[-2])
                if count["steps"] % 50 == 0:
                    print(
                        f"  Parametric_Mitral ({solver}): {count['steps']} time steps, {count['iterations']} "
                        f"iterations, time {float(message.split()[3]):.4g} of {ref['time']:g}, "
                        f"{time.perf_counter() - start:.0f} s",
                        file=sys.stderr,
                        flush=True,
                    )

        results = run(build_system(model, device=DEVICE, **FEBIO_4_13), log=progress, linear_solver=solver)
        last = results.states[-1]
        self.assertAlmostEqual(last.time, ref["time"], places=8)
        # Both codes cut the time step back from the input's 1e-4 through
        # most of the run (the time stepper, on the iteration count), and
        # not at the same steps: FEBio took 550 steps and 7,068 iterations,
        # this code 590 and 7,322 with either linear solver (cuda, December
        # 1, 2026; 585 and 6,403 on November 30, before later changes to the
        # package). So the last states are solutions of the same problem on
        # different time grids, and the counts are not compared.
        self.assertGreater(len(results.states), 101)
        self.assertEqual(count["steps"], len(results.states) - 1)
        # Displacement, to 0.5 percent of the largest (13.33 mm). Measured
        # with either linear solver (December 1, 2026): 0.006 percent at the
        # nodes of the reference, 0.0003 percent in the largest and 0.00001
        # percent in the root mean square over all nodes.
        # The measures are those of tools/compare_with_reference.py, as
        # fractions of the reference's largest.
        found = compare_with_reference().differences(model, ref, last.displacement, last.axial_force)
        d = found["displacement"]
        self.assertLess(d["at_nodes"], 5e-3, d)
        self.assertLess(d["largest"], 1e-3, d)
        self.assertLess(d["root_mean_square"], 1e-3, d)
        # Chord force, every truss, to 1 percent of the largest of its part
        # (791 and 851). Measured: 0.36 and 0.03 percent.
        self.assertEqual(sorted(ref["axial_force"]), sorted(last.axial_force))
        for part, values in ref["axial_force"].items():
            self.assertGreater(max(values), 100.0)
            self.assertLess(found["axial_force"][part], 1e-2, part)

    @all_tier("Parametric_Mitral of project 153 against FEBio develop, on the preset of this code: about 70 s on a GPU")
    @unittest.skipUnless(
        wp.get_device(DEVICE).is_cuda and HAVE_CUDSS,
        "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N",
    )
    def test_parametric_mitral_on_the_preset_against_febio_develop(self):
        """How close the preset comes to FEBio's result on a whole valve.

        The two contact models differ, so the counts are not compared and
        the tolerances allow for the smooth form's difference. Measured on
        a Quadro RTX 8000 (130 steps): displacement 0.41 percent of the
        largest at the nodes of the reference, 0.05 and 0.01 percent in the
        largest and the root mean square over all nodes; chord force 0.63
        and 0.32 percent of the largest of each part. The reference and the
        one from FEBio 4.13.0 differ by 0.07, 0.41 and 0.07 percent.
        """
        path = project_file(153, "Parametric_Mitral.feb")
        ref = json.loads((REFERENCES / "project_153_Parametric_Mitral_febio_dev.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref["input_sha256"]:
            self.skipTest(f"{path} is not the file the reference was made from")
        model = read_feb(path)
        last = run(build_system(model, device=DEVICE, **FEBIO_WARP)).states[-1]
        self.assertAlmostEqual(last.time, ref["time"], places=8)
        found = compare_with_reference().differences(model, ref, last.displacement, last.axial_force)
        d = found["displacement"]
        self.assertLess(d["at_nodes"], 1e-2, d)
        self.assertLess(d["largest"], 2e-3, d)
        self.assertLess(d["root_mean_square"], 1e-3, d)
        self.assertEqual(sorted(ref["axial_force"]), sorted(last.axial_force))
        for part in ref["axial_force"]:
            self.assertLess(found["axial_force"][part], 1.5e-2, part)


class Project134(unittest.TestCase):
    """Project 134, the mitral repairs of Aslan et al. (arXiv 2509.22865).

    `Dilation_Mitral.feb` holds step 1 of the edge-to-edge clip procedure:
    7,230 quad4 leaflet shells (isotropic Lee-Sacks, `tangent_scale` 10)
    with 95 nonlinear-spring chords, mass damping, pressure, a `contact
    potential` between the leaflets and a second one, on from time 0.0099,
    between a leaflet and the posterior arm, three rigid clip bodies (tet4)
    on fixed and prescribed rigid conditions with two prescribed revolute
    joints, and two `sticky` interfaces between the arms and the leaflets
    (penalty zero until time 0.00999), one dynamic step to time 0.01.

    Against FEBio: on the preset of this code, against FEBio develop at
    a2a2bdac (references/model_repository). In the all tier, on a GPU with
    cuDSS only, as the Parametric_Mitral test: about 75 s on a P100.
    """

    @all_tier(
        "Dilation_Mitral of project 134 against FEBio dev: step 1 of the clip on the preset, about 75 s on a P100"
    )
    @unittest.skipUnless(
        wp.get_device(DEVICE).is_cuda and HAVE_CUDSS,
        "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N",
    )
    def test_dilation_mitral_on_the_preset_against_febio_dev(self):
        path = project_file(134, "Dilation_Mitral.feb")
        ref = json.loads((REFERENCES / "project_134_Dilation_Mitral.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref["input_sha256"]:
            self.skipTest(f"{path} is not the file the reference was made from")
        model = read_feb(path)
        # The preset of this code: the smooth contact form, the exact
        # material tangent (so the input's tangent_scale is not applied) and
        # cuDSS. The reference is FEBio develop at a2a2bdac with its contact
        # potential, run on a copy with tangent_scale 1 (the record's "ran"),
        # which changes how FEBio iterates and not what it solves. The two
        # contact models differ, so the counts are not compared, and the
        # tolerances below allow for the smooth form's difference.
        results = run(build_system(model, device=DEVICE, **FEBIO_WARP))
        last = results.states[-1]
        self.assertAlmostEqual(last.time, ref["time"], places=8)
        # Displacement. Measured on one P100 (cuda, December 4, 2026; 151
        # time steps, 1,351 iterations, 104 s): the largest displacement
        # (21.96) and the root mean square over all nodes agree to 0.002 and
        # 0.12 percent, and at the 248 nodes of the reference the median
        # difference is 0.04 percent of the largest. Near one commissure,
        # about 11 mm from the clip, the leaflets fold differently in the two
        # contact models (FEBio's w_tol, the smooth form's exclusion by
        # reference distance): 480 of 7,471 leaflet nodes differ by more
        # than 5 percent of the largest displacement, up to 17 percent (14 at
        # the nodes of the reference). Neither result has facets that pass
        # through each other. So the nodes are held in the median, and the
        # largest difference only against a gross change.
        u = last.displacement
        scale = ref["displacement"]["largest"]
        nodes = model.mesh.node_index(ref["displacement"]["node_ids"])
        diff = np.linalg.norm(u[nodes] - np.array(ref["displacement"]["values"]), axis=1)
        self.assertLess(np.median(diff), 5e-3 * scale)
        self.assertLess(diff.max(), 0.25 * scale)
        self.assertLess(abs(np.linalg.norm(u, axis=1).max() - scale), 5e-3 * scale)
        rms = ref["displacement"]["root_mean_square"]
        self.assertLess(abs(np.sqrt((u**2).sum(axis=1).mean()) - rms), 1e-2 * rms)
        # The leaflet measures of the input's log data, at the last state:
        # s1 and E1 of the element set "mitral" (file mitral_p2Prolapse.csv)
        # and the contact area of the surface "ContactLeaflet".
        measures = {}
        for record in log_records(model):
            if record.file == "mitral_p2Prolapse.csv" or record.surface == "ContactLeaflet":
                where = record.surface or "mitral"
                values = record_values(model, record, last)
                for j, name in enumerate(record.names):
                    measures[f"{where}.{name}"] = values[:, j]
        # The 95th percentiles of s1 and E1 over the 7,230 leaflet elements,
        # to 1 percent. Measured: s1 521.4 against 520.3 (0.2 percent), E1
        # 0.3282 against 0.3287 (0.14 percent).
        for key in ("mitral.s1", "mitral.E1"):
            p95 = np.percentile(measures[key], 95)
            self.assertLess(abs(p95 / ref["log_data"][key]["p95"] - 1), 1e-2, (key, p95))
        # The contact area is another measure in the two models: the smooth
        # form does not count the pairs between nearby points of one leaflet
        # that FEBio's w_tol leaves active
        # (findings/2026-12-01_mitral-closure-contact-forms.md; on
        # P2Prolapse_Mitral 74.0 against 91.6). Measured: 74.70 against
        # FEBio's 95.25, a ratio of 0.784. Held to that ratio within 0.03.
        area = float(measures["ContactLeaflet.contact area"][0])
        febio_area = ref["log_data"]["ContactLeaflet.contact area"][0]
        self.assertLess(abs(area / febio_area - 0.784), 0.03, (area, febio_area))


if __name__ == "__main__":
    unittest.main()
