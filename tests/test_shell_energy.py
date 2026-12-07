# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's strain energy outputs on shells: the log variables `sed` and
`devsed` and the plot variable `element strain energy`.

FEBio counterpart (read at e4df3f8; docs/design/output.md, section 3.6)
    sed     FELogElemStrainEnergyDensity (FEBioMechData.cpp): the mean over
            the integration points of the material's StrainEnergyDensity.
    devsed  FELogElemDevStrainEnergyDensity: the same with
            DevStrainEnergyDensity of an uncoupled material, 0 otherwise.
    element strain energy
            FEPlotElementStrainEnergy (FEBioMechPlot.cpp): per element, the
            sum over the points of StrainEnergyDensity detJ0 w, for a shell
            through _writeIntegratedElementValueT (FESSIShellDomain.cpp).
    For `viscoelastic` and `prestrain elastic` FEBio's StrainEnergyDensity is
    0 (FEViscoElasticMaterial.h; FEPrestrainElastic does not override the
    base class), and so are all three outputs.

Cases: the en_ inputs of references/small_problems (generate_shell_energy.py),
run in FEBio 4.13.0 (e4df3f8). One flat tri3 and one flat quad4 element
stretched biaxially by 1.05 (`isotropic elastic` and neo-Hookean on
`elastic-shell`, Mooney-Rivlin on `three-field-shell`), where the energy has
a closed form; the quad4 with `viscoelastic` and with `prestrain elastic`;
the tipped elements under a small follower pressure (neo-Hookean, bending);
and the 18 tri3 of sh_tri3_patch in Mooney-Rivlin on `three-field-shell`
under a pressure.

Quantities and tolerances
    FEBio against the closed form (no Warp): sed to 1e-10 of the largest
    value (FEBio's log has 12 digits; seen: 2e-12); devsed to 1e-8 (seen:
    1.5e-9 with Mooney-Rivlin: W is stationary in the thickness stretch
    where sigma_zz = 0, W_dev is not, so devsed shows where Newton stopped;
    FEBio-Warp, which stops at the same place, agrees with FEBio's to
    5e-13); element
    strain energy to 1e-6 (FEBio's plot file is single precision; seen:
    3e-8).
    FEBio-Warp against FEBio, every state, every element: sed and devsed to
    1e-8 of the case's largest value (seen: 7e-10 on the bent elements,
    2e-12 on the others), element strain energy to 1e-6 (single precision;
    seen: 4.5e-8), from the results and from the files this code writes.
    Gradient: the sum of the element strain energies against central
    differences of whole runs, with respect to one material parameter and
    the pressure, to 1e-5 relative, on one quad4 element and on the sheet.
"""

import hashlib
import json
import math
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb, read_xplt, write_xplt
from febio_warp.output import registry
from febio_warp.output.logdata import read_log_records, write_logfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
PART = "Part1"
SHAPES = {"tri3": 0.5, "quad4": 1.0}  # reference area of the flat element
THICKNESS = 0.1
STRETCH = 1.05
E, NU = 10.0, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
C1, C2, K = 120.0, 35.0, 5000.0
CLOSED = ("isotropic_elastic", "neo_hookean", "mooney_rivlin_three")
ALL = (
    *(f"en_biaxial_{s}_{m}" for s in SHAPES for m in CLOSED),
    "en_biaxial_quad4_viscoelastic",
    "en_biaxial_quad4_prestrain",
    "en_pressure_tri3",
    "en_pressure_quad4",
    "en_patch_mooney_rivlin",
)


def reference(case):
    """FEBio's log records and plot file of a case, with the input checked
    against the hash the reference was made from."""
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_xplt(CASES / "febio" / f"{case}.xplt"), deck


def energy_record(records):
    """values[state][element] = (sed, devsed, J) of a list of log records."""
    (rec,) = [r for r in records if list(r["data"]) == ["sed", "devsed", "J"]]
    return np.array(rec["values"], dtype=np.float64)


def plot_values(plot_file, name):
    """(states, elements) of a domain variable of one part, or None per
    state where the file holds no value for it."""
    index = [i for i, item in enumerate(plot_file.dictionary["domain"]) if item.name == name]
    if not index:
        raise KeyError(name)
    out = []
    for state in plot_file.states:
        data = state.data["domain"][index[0]]
        out.append(np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in data.values()]) if data else None)
    return out


def energy(key, F):
    """(W, W_dev) of a material at F, as FEBio defines them."""
    C = F.T @ F
    J = np.linalg.det(F)
    I1 = np.trace(C)
    if key == "isotropic_elastic":
        G = 0.5 * (C - np.eye(3))
        return LAM / 2 * np.trace(G) ** 2 + MU * np.sum(G * G), 0.0
    if key == "neo_hookean":
        return MU / 2 * (I1 - 3) - MU * math.log(J) + LAM / 2 * math.log(J) ** 2, 0.0
    I2 = 0.5 * (I1**2 - np.trace(C @ C))
    dev = C1 * (I1 * J ** (-2 / 3) - 3) + C2 * (I2 * J ** (-4 / 3) - 3)
    return dev + K / 2 * math.log(J) ** 2, dev


def closed_form(key, s):
    """(W, W_dev) under F = diag(s, s, s_z) with sigma_zz = 0: s_z from
    dW/ds_z = 0, by bisection on a central difference."""

    def dW(z, h=1e-5):
        return (energy(key, np.diag([s, s, z + h]))[0] - energy(key, np.diag([s, s, z - h]))[0]) / (2 * h)

    lo, hi = 0.5, 1.2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dW(lo) * dW(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return energy(key, np.diag([s, s, 0.5 * (lo + hi)]))


class FebioAgainstClosedForm(unittest.TestCase):
    """FEBio's own outputs against the closed form of the biaxial cases,
    before FEBio-Warp is compared with them. No device."""

    def test_sed_devsed_and_element_strain_energy(self):
        for shape, area in SHAPES.items():
            for key in CLOSED:
                case = f"en_biaxial_{shape}_{key}"
                with self.subTest(case=case):
                    ref, plot, _ = reference(case)
                    (rec,) = [r for r in ref["records"] if r["data"] == ["sed", "devsed", "J"]]
                    values = energy_record(ref["records"])
                    element = plot_values(plot, "element strain energy")
                    for t, time in enumerate(rec["times"]):
                        W, W_dev = closed_form(key, 1.0 + (STRETCH - 1.0) * time)
                        scale = closed_form(key, STRETCH)[0]
                        self.assertLess(abs(values[t, 0, 0] - W), 1e-10 * scale)
                        # devsed is not stationary in the thickness stretch, as W is,
                        # so it shows where Newton stopped (dtol 1e-7): looser.
                        self.assertLess(abs(values[t, 0, 1] - W_dev), 1e-8 * scale)
                        self.assertLess(abs(element[t][0] - W * area * THICKNESS), 1e-6 * scale * area * THICKNESS)

    def test_what_febio_writes_for_these_shells(self):
        """FEBio lists `strain energy density` but writes no value for a
        shell (Save returns false for a domain that is not solid); its
        `current element strain energy` is 0 in a static step (m_Wt is set
        only at alpha_f = 1/2); and its sed and element strain energy are 0
        for viscoelastic and prestrain elastic while the stress is not."""
        for case in ALL:
            with self.subTest(case=case):
                _, plot, _ = reference(case)
                self.assertTrue(all(v is None for v in plot_values(plot, "strain energy density")))
                self.assertTrue(all(np.all(v == 0.0) for v in plot_values(plot, "current element strain energy")))
        for case in ("en_biaxial_quad4_viscoelastic", "en_biaxial_quad4_prestrain"):
            with self.subTest(case=case):
                ref, plot, _ = reference(case)
                self.assertTrue(np.all(energy_record(ref["records"])[..., :2] == 0.0))
                self.assertTrue(all(np.all(v == 0.0) for v in plot_values(plot, "element strain energy")))
                self.assertGreater(np.abs(plot_values(plot, "stress")[-1]).max(), 0.5)


class Registry(unittest.TestCase):
    """The plot variable is FEBio's: name, type and format as in FEBio's
    plot file dictionary. No device."""

    def test_element_strain_energy_is_typed_as_febio(self):
        variable = registry.plot_variable("element strain energy")
        self.assertEqual(variable.febio_class, "FEPlotElementStrainEnergy")
        _, plot, _ = reference("en_pressure_quad4")
        (item,) = [i for i in plot.dictionary["domain"] if i.name == "element strain energy"]
        self.assertEqual((variable.category, variable.type, variable.fmt), ("domain", item.type, item.fmt))
        # `strain energy density` is built for solid parts and, as FEBio,
        # writes no value for a shell (tests/test_element_outputs.py);
        # `current element strain energy` is not built: m_Wt is 0 in a
        # static step (docs/design/output.md, section 3.6).
        variable = registry.plot_variable("strain energy density")
        (item,) = [i for i in plot.dictionary["domain"] if i.name == "strain energy density"]
        self.assertEqual((variable.category, variable.type, variable.fmt), ("domain", item.type, item.fmt))
        self.assertIsNone(registry.plot_variable("current element strain energy"))


class FebioAgreement(unittest.TestCase):
    """FEBio-Warp against FEBio on every en_ case: the results, and the plot
    file and log this code writes."""

    def compare(self, case):
        ref, plot, deck = reference(case)
        model = read_feb(deck)
        results = run(build_system(model, device=DEVICE))
        febio_log = energy_record(ref["records"])
        febio_element = plot_values(plot, "element strain energy")
        self.assertEqual(len(results.states), len(febio_element))
        scale_log = max(np.abs(febio_log[..., 0]).max(), 1e-300)
        scale_element = max(*(np.abs(v).max() for v in febio_element), 1e-300)
        for t, state in enumerate(results.states):
            np.testing.assert_allclose(
                state.strain_energy_density[PART], febio_log[t, :, 0], rtol=0, atol=1e-8 * scale_log
            )
            np.testing.assert_allclose(
                state.dev_strain_energy_density[PART], febio_log[t, :, 1], rtol=0, atol=1e-8 * scale_log
            )
            np.testing.assert_allclose(
                state.element_strain_energy[PART], febio_element[t], rtol=0, atol=1e-6 * scale_element
            )
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            write_xplt(model, results, folder / "out.xplt")
            write_logfile(model, results, folder / "out.log")
            written = read_xplt(folder / "out.xplt")
            ours_element = plot_values(written, "element strain energy")
            # Listed, as FEBio lists it, with no value for the shell part.
            self.assertTrue(all(v is None for v in plot_values(written, "strain energy density")))
            ours_log = energy_record(read_log_records(folder / "out.log"))
        for t in range(len(results.states)):
            np.testing.assert_allclose(ours_element[t], febio_element[t], rtol=0, atol=1e-6 * scale_element)
        np.testing.assert_allclose(ours_log[..., :2], febio_log[..., :2], rtol=0, atol=1e-8 * scale_log)
        return results

    def test_biaxial_elements(self):
        for shape in SHAPES:
            for key in CLOSED:
                with self.subTest(shape=shape, material=key):
                    self.compare(f"en_biaxial_{shape}_{key}")

    def test_zero_for_viscoelastic_and_prestrain_elastic(self):
        """FEBio's 0, also where this code has an energy of the prestrain
        material (materials/prestrain.py); it is not written under FEBio's
        names."""
        for case in ("en_biaxial_quad4_viscoelastic", "en_biaxial_quad4_prestrain"):
            with self.subTest(case=case):
                results = self.compare(case)
                self.assertTrue(np.all(results.states[-1].element_strain_energy[PART] == 0.0))
                self.assertGreater(np.abs(results.states[-1].stress[PART]).max(), 0.5)

    def test_one_element_under_a_pressure(self):
        for shape in SHAPES:
            with self.subTest(shape=shape):
                self.compare(f"en_pressure_{shape}")

    def test_the_tri3_sheet(self):
        """The 18 tri3 of sh_tri3_patch, Mooney-Rivlin on three-field-shell:
        sed is W_dev + U(J) with J of the point, not the element's
        dilatation, so sed and devsed differ element by element."""
        results = self.compare("en_patch_mooney_rivlin")
        last = results.states[-1]
        self.assertEqual(last.element_strain_energy[PART].shape, (18,))
        self.assertTrue(np.all(last.strain_energy_density[PART] > last.dev_strain_energy_density[PART]))


@wp.kernel
def _total(element: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    e = wp.tid()
    wp.atomic_add(out, 0, element[e])


def total_strain_energy(system, state):
    """The sum of the element strain energies of the shell part, on the
    current tape."""
    domain = system.terms[0]
    _, _, element = domain.strain_energy(state)
    out = wp.zeros(1, dtype=wp.float64, requires_grad=True, device=DEVICE)
    wp.launch(_total, dim=domain.count, inputs=[element], outputs=[out], device=DEVICE)
    return out


class Gradient(unittest.TestCase):
    """d(sum of element strain energies)/d(parameter) on the tape, through
    the equilibrium solve (sensitivity/adjoint.py, solve_on_tape) and the
    energy kernel, against central differences of whole runs. The energy
    reads the material parameters directly and through the displacement;
    the pressure acts through the displacement alone."""

    def check(self, case, material_index, pressure_key, rel_step=1e-5):
        from febio_warp.sensitivity.adjoint import solve_on_tape

        _, _, deck = reference(case)
        system = build_system(read_feb(deck), device=DEVICE)
        params = system.parameters()
        material = params[f"{PART}.material"]
        pressure = params[pressure_key]

        tape = wp.Tape()
        state = solve_on_tape(system, tape)
        with tape:
            loss = total_strain_energy(system, state)
        tape.backward(loss)
        adjoint = (float(material.grad.numpy()[0][material_index]), float(pressure.grad.numpy()[0]))
        tape.zero()

        def value():
            final = run(system, keep_states=True)[1][-1]
            return float(total_strain_energy(system, final).numpy()[0])

        differences = []
        for array, index in ((material, (0, material_index)), (pressure, (0,))):
            base = array.numpy().copy()
            h = rel_step * abs(float(base[index]))
            values = []
            for sign in (1.0, -1.0):
                trial = base.copy()
                trial[index] += sign * h
                array.assign(trial)
                values.append(value())
            array.assign(base)
            differences.append((values[0] - values[1]) / (2 * h))
        for name, a, d in zip(("material", "pressure"), adjoint, differences):
            with self.subTest(parameter=name):
                self.assertGreater(abs(d), 0.0)
                self.assertLess(abs(a - d), 1e-5 * abs(d))

    def test_one_quad4_element(self):
        """Neo-Hookean E (entry 0 of the material) and the pressure."""
        self.check("en_pressure_quad4", 0, "inflate.pressure")

    def test_the_tri3_sheet(self):
        """Mooney-Rivlin c1 on three-field-shell and the pressure."""
        self.check("en_patch_mooney_rivlin", 0, "inflate.pressure")


if __name__ == "__main__":
    unittest.main()
