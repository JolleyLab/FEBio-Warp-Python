"""The kernels of the package under Warp's deterministic mode (run to run).

Warp's mode (wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN) sums
the atomic additions of a kernel in a fixed order. It refuses to compile a
kernel in which one array takes atomic sums and is also written or read
directly. Five kernels, in four modules, were refused until December 16,
2026, and were rewritten to write each slot once (docs/design/linear_solve.md,
"Repeatability from run to run"):

    elements/beam_domain.py         _stiffness         owned slots, assigned
    elements/fiber_beam_domain.py   _stiffness         owned slots, assigned
    contact/sliding_elastic.py      _stiffness         owned slots, assigned
    assembly/reduction.py           _carry_residual    shared slots: the terms
                                    and _spread        formed in one kernel and
                                                       added by one atomic sum
                                                       each in another

and two more were refused in their backward pass, on a tape on CUDA:

    elements/three_field_domain.py  element_pass       owned gbar, summed in
                                                       a local matrix, written
                                                       once
    contact/search.py               fill_pairs, and    off the tape: integer
                                    count_pairs with   outputs, zero adjoint
                                    the same loop

Those two are a check at run time on CUDA, not when compiling; the gradient
tests that tape them (test_three_field.py, test_shell_energy.py,
test_shell_materials.py, test_tangent_coloring.py, test_forward_sensitivity.py,
test_truss_design_gradients.py) cover them when run on a GPU with
FEBIO_WARP_TEST_DETERMINISTIC=1.

What is covered:

    compile     the modules of those kernels compile with the mode on, on the
                device of the run (the refusal is made when the code is
                generated, so CPU shows it too); comprehensive: every module
                of the package that holds kernels when imported (not the
                kernels factories make when a system is built)
    repeat      on a GPU, with the mode on, a small beam case, a small
                sliding-elastic case and a case with rigid nodes (whose
                residual and increment go through the reduction) run to the
                end twice and give the same displacement at every converged
                state, to the last bit

The blocks themselves are unchanged: each slot sums the same terms in the
same order as before, and the end states of these cases, of the spun arm and
of a fiber-beam arm were found bitwise equal to those of the previous code on
CPU when the change was made. The tangents are checked against central
differences of the residual by the tests that already did so
(test_beam.py, test_fiber_beam.py, test_sliding_elastic.py), and the
reduction by test_reduction.py.

The tests can be run with the mode on throughout: FEBIO_WARP_TEST_DETERMINISTIC=1
(tests/support.py).
"""

import importlib
import os
import pathlib
import pkgutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

import febio_warp

#: The modules of the kernels the mode refused before December 16, 2026.
CHANGED = (
    "febio_warp.elements.beam_domain",
    "febio_warp.elements.fiber_beam_domain",
    "febio_warp.contact.sliding_elastic",
    "febio_warp.assembly.reduction",
)

#: As tools/measure_newton.py --deterministic and tests/support.py: the bound
#: on the atomic writes of one thread in a loop the mode cannot bound itself.
MODE = {"deterministic": wp.DeterministicMode.RUN_TO_RUN, "deterministic_max_records": 8}

#: Small inputs of references/small_problems/inputs for the two runs: a beam,
#: sliding-elastic contact, and rigid nodes (the reduction).
REPEATED = ("bm_cantilever_3d", "se_patch_to_target", "rn_release_free")


def compile_in_mode(module) -> None:
    """Compile a module of the package with the mode on, on DEVICE, and put
    its options back. Raises Warp's error if the mode refuses a kernel."""
    before = dict(wp.get_module_options(module))
    wp.set_module_options(dict(MODE), module)
    try:
        wp.load_module(module, device=DEVICE)
    finally:
        wp.set_module_options({key: before[key] for key in MODE}, module)


class Compiles(unittest.TestCase):
    """Each module that held a refused kernel compiles with the mode on."""

    def test_the_kernels_once_refused_compile_in_the_mode(self):
        for name in CHANGED:
            with self.subTest(module=name):
                compile_in_mode(importlib.import_module(name))

    @comprehensive_tier("every module of the package compiled once more, in the mode; minutes when not cached")
    def test_every_module_defined_at_import_compiles_in_the_mode(self):
        """The modules of the package that hold kernels when imported. Not
        the kernels a factory makes when a system is built (module="unique":
        the material and three-field kernels, the brick factories, the fiber
        and history updates); those are compiled in the mode by a run of the
        tests with FEBIO_WARP_TEST_DETERMINISTIC=1."""
        for info in pkgutil.walk_packages(febio_warp.__path__, "febio_warp."):
            module = importlib.import_module(info.name)
            if not any(isinstance(v, wp.Kernel) for v in vars(module).values()):
                continue
            with self.subTest(module=info.name):
                compile_in_mode(module)


@unittest.skipUnless(
    DEVICE.startswith("cuda"), "the mode orders atomic sums on CUDA; on CPU a kernel runs in one thread"
)
@comprehensive_tier("six small runs in a process of their own, which compiles the package in the mode; about a minute")
class RepeatsToTheBit(unittest.TestCase):
    """With the mode on, two runs of one input on one GPU give the same end
    state to the last bit.

    This is a determinism check, not a comparison with a reference: it
    compares two runs on the same card with each other and stores nothing, so
    it is outside the rule that results are compared within tolerances. It
    holds only with the mode on; without it the atomic sums of the residual
    can be rounded in another order from one run to the next. The linear
    solve is on the host ("direct"): cuDSS, the default of a run on a GPU
    with the `gpu` extra, has its own deterministic mode (cudss.DETERMINISTIC),
    and without it the two runs differ in the last digits."""

    def test_two_runs_agree_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "runs.npz")
            env = dict(os.environ, FEBIO_WARP_TEST_DEVICE=DEVICE)
            script = pathlib.Path(__file__).with_name("deterministic_runs.py")
            done = subprocess.run(
                [sys.executable, str(script), out, *REPEATED], env=env, capture_output=True, text=True, timeout=1800
            )
            self.assertEqual(done.returncode, 0, done.stderr[-4000:])
            with np.load(out) as runs:
                self.assertEqual(str(runs["deterministic"]), str(wp.DeterministicMode.RUN_TO_RUN))
                self.assertEqual(int(runs["deterministic_max_records"]), 8)
                for name in REPEATED:
                    with self.subTest(case=name):
                        first, second = runs[f"{name}/1"], runs[f"{name}/2"]
                        self.assertGreater(len(first), 1)
                        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
