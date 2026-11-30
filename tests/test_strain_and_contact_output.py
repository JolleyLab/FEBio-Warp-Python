"""Outputs that FEBio FINESSE reads: Lagrange strain, its principal values,
and the gap and pressure of the enforcing interface.

DRAFT (shape enforcement, November 2026). What is covered:

    FEBio       `se_patch_to_target` of references/small_problems against
                FEBio 4.13.0 (source build at e4df3f8): the log variables
                Ex, Ey, Ez, Exy, Eyz, Exz and E1, E2, E3 of all 36 leaflet
                elements at every step
    results     "contact gap" and "contact pressure" per facet are in the
                results of every state, under the interface's name
    plot file   "Lagrange strain" is written, for the leaflet and not for
                the fixed rigid part (as FEBio), and read back
    kernel      the strain is a kernel on the State: the gradient of a
                strain measure with respect to the solution, from a tape,
                against central differences

Measured, CPU and CUDA: strain components to 1.2e-11 absolute (of 0.053),
principal values to 8e-10 (of 0.065). The principal values use FEBio's
closed form (mat3ds::exact_eigen), which loses digits through an arcsine.
"""

import hashlib
import json
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.io import read_feb, read_xplt, write_xplt
from warp_febio.model import Record

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "se_patch_to_target"


def load(case=CASE):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load()
        cls.system = build_system(cls.model, device=DEVICE)
        cls.results = run(cls.system)

    def test_lagrange_strain_and_principal_values_against_febio(self):
        rec = next(r for r in self.ref["records"] if "Ex" in r["data"])
        self.assertEqual(rec["data"], ["Ex", "Ey", "Ez", "Exy", "Eyz", "Exz", "E1", "E2", "E3"])
        logged = np.array(rec["values"])
        strain = np.stack([s.lagrange_strain["Leaflet"] for s in self.results.states])
        principal = np.stack([s.principal_strain["Leaflet"] for s in self.results.states])
        self.assertEqual(strain.shape, logged[:, :, :6].shape)
        self.assertGreater(abs(logged).max(), 0.05)  # strains of several percent
        np.testing.assert_allclose(strain, logged[:, :, :6], rtol=0, atol=1e-9)
        np.testing.assert_allclose(principal, logged[:, :, 6:], rtol=0, atol=1e-8)
        self.assertTrue((np.diff(principal, axis=2) <= 1e-15).all())  # descending

    def test_contact_gap_and_pressure_are_in_every_state(self):
        rec = next(r for r in self.ref["records"] if "contact gap" in r["data"])
        logged = np.array(rec["values"])
        for k, state in enumerate(self.results.states[1:], start=1):
            out = state.contact["enforce"]
            np.testing.assert_allclose(out["contact gap"], logged[k][:, 0], rtol=0, atol=1e-8)
            np.testing.assert_allclose(out["contact pressure"], logged[k][:, 1], rtol=0, atol=1e-7)

    def test_plot_file_holds_the_strain(self):
        # The input asks for displacement, stress and reaction forces; ask for the strain too.
        _, model = load()
        model.output.child("plotfile").children.append(Record("var", {"type": "Lagrange strain"}))
        row = next(line for line in inspect_model(model).table().splitlines() if "Lagrange strain" in line)
        self.assertIn("implemented", row)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "out.xplt"
            write_xplt(model, self.results, path)
            plot = read_xplt(path)
        names = [item.name for items in plot.dictionary.values() for item in items]
        self.assertIn("Lagrange strain", names)
        index = [item.name for item in plot.dictionary["domain"]].index("Lagrange strain")
        final = plot.states[-1].data["domain"][index]
        leaflet = np.asarray(final[1]).reshape(-1, 6)
        want = self.results.states[-1].lagrange_strain["Leaflet"]
        np.testing.assert_allclose(leaflet, want, rtol=0, atol=1e-7)  # single precision in the file
        # The fixed rigid target has no strain in the file, as in FEBio's
        # (FEPlotLagrangeStrain::Save returns false for a rigid material).
        self.assertNotIn(2, final)

    def test_strain_is_a_kernel_a_tape_can_differentiate(self):
        domain = next(t for t in self.system.terms if t.name == "Leaflet")
        u0 = self.results.states[-1]
        state = self.system.state(requires_grad=True)
        full = np.zeros((self.system.n, 3))
        entry = self.system.fields.entries_of("displacement")
        full[entry] = u0.displacement
        shell = self.system.fields.entries_of("shell displacement")
        full[shell[shell >= 0]] = u0.shell_displacement[shell >= 0]
        state.u.assign(full)

        def measure(values):
            # The sum over all points of the largest principal strain.
            s = self.system.state()
            s.u.assign(values)
            return float(domain.lagrange_strain(s)[1].numpy()[:, :, 0].sum())

        tape = wp.Tape()
        with tape:
            _, principal = domain.lagrange_strain(state)
        seed = np.zeros(principal.shape + (3,))
        seed[:, :, 0] = 1.0
        tape.backward(grads={principal: wp.array(seed, dtype=wp.vec3d, device=self.system.device)})
        gradient = state.u.grad.numpy()
        self.assertGreater(abs(gradient).max(), 0.0)
        rng = np.random.default_rng(2)
        h = 1e-6
        for _ in range(4):
            du = rng.standard_normal(full.shape)
            fd = (measure(full + h * du) - measure(full - h * du)) / (2 * h)
            self.assertAlmostEqual(float((gradient * du).sum()), fd, delta=1e-6 * max(abs(fd), 1.0))


if __name__ == "__main__":
    unittest.main()
