"""Gradients through the closure of the open mitral input, and a few steps of
an optimization with them, with a count of what the linear solver was asked.

The input is the one of mitral_closure.py (FEBio model repository, project
134): 7,200 quad4 shells, 100 chord springs, pressure, mass damping, leaflet
self-contact, dynamic. Here it runs on the `febio_warp`
preset (analysis/choices.py), with the smooth contact tier
(contact/in_run.py), and then:

1. The soft contact area at the end of the run (contact/objectives.py, with
   a traction scale of a tenth of the pressure) is differentiated with
   respect to every parameter of the model at once, by the reverse sweep
   over the steps (sensitivity/over_steps.py): the leaflet material, the
   rest length and the force curve of every chord, the pressure. The
   gradient is that of this run, with the input's time stepper and `dtol`.
   A contact output at the end time needs a check in the time step and the
   tolerance before its gradient is used: that in the pressure changed
   by over half with the steps halved (docs/design/sensitivity.md, section 17).
2. Optionally, a few steps of gradient ascent on the chord rest lengths
   raise that area: each step is one closure and one reverse sweep. It
   shows the chain working end to end on a public input. It is not a
   repair plan.

Along the way the calls to cuDSS are counted and timed: how often the
pattern of the matrix changed and the analysis was repeated, and the time
in analysis against factorization and solve (docs/design/linear_solve.md,
section 6, "cuDSS on the device").

    uv run examples/valve/closure_gradient.py [device] [ascent steps] [largest change of a rest length per step]

It needs a CUDA device and the optional "cudss" solver
(solvers/linear/cudss.py). About 2 minutes for the gradient (254 steps), and 2 more per
ascent step, on a Quadro RTX 8000.
"""

import collections
import pathlib
import sys
import time

import numpy as np
import warp as wp

import febio_warp.solvers.linear.cudss as cudss
from febio_warp.analysis.choices import FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.contact.objectives import coaptation_measures
from febio_warp.io import read_feb
from febio_warp.sensitivity.over_steps import run_gradient

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASE = ROOT / "references" / "febio" / "originals" / "cardiofem" / "valve_pressurization"
PRESSURE = 13.3  # of the input


class SolverCount:
    """Counts and times the calls to cuDSS, from outside the solver module:
    an analysis (a new solver, made when the pattern of the matrix differs
    from the last one) and a factorization with its solve."""

    def __init__(self, device):
        self.device = device
        self.time = collections.Counter()
        self.calls = collections.Counter()
        self._wrap("__init__", "analysis")
        self._wrap("solve", "factorization and solve")

    def _wrap(self, method, label):
        inner = getattr(cudss.CudssSolver, method)

        def timed(*args, **kwargs):
            wp.synchronize_device(self.device)
            start = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                wp.synchronize_device(self.device)
                self.time[label] += time.perf_counter() - start
                self.calls[label] += 1

        setattr(cudss.CudssSolver, method, timed)

    def take(self):
        """The counts since the last call, as text."""
        parts = [
            f"{label}: {self.calls[label]} calls, {self.time[label]:.1f} s ({1e3 * self.time[label] / max(self.calls[label], 1):.0f} ms each)"
            for label in ("analysis", "factorization and solve")
        ]
        self.time.clear()
        self.calls.clear()
        return "; ".join(parts)


def closure_and_gradient(system, measures, count, log):
    """One closure and one reverse sweep. Returns the soft contact area, its
    gradient by parameter set, and the contact results of the last state."""
    output = measures.output("soft contact area")
    start = time.perf_counter()
    results, states = run(system, linear_solver="cudss", keep_states=True)
    forward = time.perf_counter() - start
    iterations = sum(s.iterations for s in results.states[1:])
    log(f"  closure: {len(states) - 1} steps, {iterations} Newton iterations, {forward:.0f} s. {count.take()}")
    value, dJ_du = output(states[-1].u.numpy())
    start = time.perf_counter()
    gradient = run_gradient(system, states, {-1: dJ_du}, "cudss")
    log(f"  reverse sweep: {time.perf_counter() - start:.0f} s. {count.take()}")
    last = next(iter(results.states[-1].contact.values()))
    crossings = max(next(iter(s.contact.values()))["intersecting facet pairs"] for s in results.states)
    return value, gradient, last, crossings


def main(device="cuda:0", ascent_steps=0, largest_change=0.5, log=print):
    wp.config.quiet = True
    system = build_system(read_feb(CASE / "mitral_p2prolapse.feb"), device=device, **FEBIO_WARP)
    measures = coaptation_measures(system, 0.1 * PRESSURE)
    count = SolverCount(system.device)
    parameters = system.parameters()
    log(
        f"{3 * system.n} unknowns, {sum(a.numpy().size for a in parameters.values())} parameters in {len(parameters)} sets"
    )

    value, gradient, last, crossings = closure_and_gradient(system, measures, count, log)
    log(
        f"soft contact area at the end: {value:.3f} "
        f"(reference contact area {last['reference contact area']:.2f}, {last['pairs']} pairs)"
    )
    log("largest sensitivity of it in each parameter set (of this run: check it in the time step and the tolerance):")
    for key, g in gradient.items():
        index = np.unravel_index(np.argmax(abs(g)), g.shape)
        log(f"  {key:42s} {g[index]: .4e}  at {tuple(int(i) for i in index)}")

    # Gradient ascent on the chord rest lengths: the gradient scaled so that
    # the largest change of a rest length in a step is `largest_change`,
    # halved if the area does not grow.
    keys = [key for key in parameters if key.endswith(".rest_length")]
    start_lengths = {key: parameters[key].numpy().copy() for key in keys}
    lengths = {key: v.copy() for key, v in start_lengths.items()}
    for step in range(1, ascent_steps + 1):
        scale = largest_change / max(abs(gradient[key]).max() for key in keys)
        while True:
            trial = {key: lengths[key] + scale * gradient[key] for key in keys}
            for key in keys:
                parameters[key].assign(trial[key])
            new_value, new_gradient, last, crossings = closure_and_gradient(system, measures, count, log)
            if new_value > value:
                break
            scale *= 0.5
        moved = max(abs(trial[key] - start_lengths[key]).max() for key in keys)
        log(
            f"ascent step {step}: soft contact area {new_value:.3f} ({new_value - value:+.3f}); reference contact area "
            f"{last['reference contact area']:.2f}; largest change of a rest length so far {moved:.2f}; "
            f"most intersecting facet pairs in a state {crossings}"
        )
        lengths, value, gradient = trial, new_value, new_gradient
    for key in keys:  # leave the system as the input has it
        parameters[key].assign(start_lengths[key])
    return value, gradient


if __name__ == "__main__":
    args = sys.argv[1:]
    main(
        device=args[0] if args else "cuda:0",
        ascent_steps=int(args[1]) if len(args) > 1 else 0,
        largest_change=float(args[2]) if len(args) > 2 else 0.5,
    )
