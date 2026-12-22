# Stop at rest

**A proposal: nothing here is built.** A dynamic run may be let go on past its end time until the
model has stopped moving, so that an objective reads a settled state and not a transient.

## 1. Summary

- The need: the public mitral closure of model repository project 134 (`mitral_p2prolapse.feb`)
  still moves 0.6 to 0.9 mm past its end time, more than a 1 % chord change moves it
  ([finding](../../findings/2026-11-30_equilibrate-mitral-closure.md)).
- Off by default. Without it `run` is unchanged; with it the run to the end time is unchanged too,
  and whole windows of time are added after it.
- FEBio has no counterpart: its step ends at `m_tend` (`FEAnalysis::Solve`, FEBio 4.13.0 `e4df3f8`).
  The register row of [beyond_febio.md](beyond_febio.md) comes with the code and its test.

## 2. How it runs

```mermaid
flowchart LR
    A["run to the end time"] --> B["one more window T"]
    B --> C{"at rest?"}
    C -- "no, until rest_max" --> B
    C -- yes --> F["State at rest"]
```

## 3. Design

**The test.** Window ends are t_k = t_end + k T. With d_k the largest nodal |u(t) - u(t_(k-1))|
over the displacement entries and over every converged State t of window k, and r_k = d_k / d_(k-1), the travel still to come is estimated as
e_k = d_k r_k / (1 - r_k), the tail of a geometric series; for one decaying mode it is exact and
does not depend on T. The run is at rest when r_k < 1 and e_k <= `rest_tol` U_k at two window ends
running, U_k being the largest nodal |u(t_k)|. So the earliest stop is the third window.

- The largest node, not a sum: a sum hides a moving free edge and changes with the mesh.
- Every State of the window counts, not its two ends: a swing whose period divides T returns to
  where it was and would pass for rest. For a decay without a swing the two are the same.
- A window is a fixed time, never one time step, so a cut step, a retry or one small step changes
  little; the stepper must hit each window's end.
- A distance, not a force
  ([finding](../../findings/2026-11-30_equilibrate-stop-rule.md)); `rest_measures` is recorded
  beside it, not tested.
- `rest_tol` near round-off meets the idle time step of
  [run_path.md](run_path.md#a-time-step-at-rest): refused below a floor.

**Past the end time.** The last step's end moves by T at a time (`tend` of `_run_steps`, the
record's `step_end`). The time stepper goes on with its values; `dtmax` is its value at the end
time, and there are no must points after it. Loads must not change: SR3. The last step only: moving
an earlier step's end would shift every later load curve. A static last step is refused, since its
states are equilibria already.

**Output.** Plot and log levels fire at the input's end time as now. Past it only the State at rest
is added, under FEBio's names. Every converged State goes to `keep_states` and `on_state`.

**How it is asked for.** `run(system, rest=Rest(tol, window, max_time, until))`; `[control]` keys
`rest_tol`, `rest_window`, `rest_max`, `rest_until` of a run file; `--rest` on the command line.
`until` adds a fixed number of windows with no test (section 4).

**What a State records.** `State.restart.rest`, an optional key of the state file: the input's end
time, T, `rest_tol`, d_k, r_k, e_k, U_k, windows done, `reached`, `imbalance` and `motion`. A run
continued from it with the option tests on; without it, it has ended.

**Never at rest.** After `rest_max` the run raises `NotAtRest`, a `SolveError`, handing back the
last State with `reached` false, as any exit does.

## 4. Gradients

The adjoint is as now. What it is the gradient of:

- The stopping time is a whole number of windows, so it is piecewise constant in the parameters.
  Between its jumps the run is a run to a fixed time, and the reverse sweep over every State, the
  added ones too (`run_gradient`), gives its exact gradient. At a jump the objective steps by at
  most the remaining travel, `rest_tol` U times its sensitivity to the displacements.
- No history, a regular static stiffness: `equilibrium_gradient` at the State at rest is the
  gradient of the settled limit, in one solve. The two differ by terms of the order of `rest_tol`.
- With history, sticky contact or friction, or a node held only by slack members, the settled state
  depends on the path and only the sweep is right.
- A difference check of whole runs holds fixed: the time grid (no time steppers, as
  [sensitivity.md](sensitivity.md), section 15), the number of windows of the base run
  (`rest_until`, test off), the tolerances, and both deterministic modes. Letting each moved run
  choose its own stop differences the jumps.

## 5. Tests proposed

1. One damped mass on a spring, step load: e_k against the closed form; the same stop time at half
   the time step and with one forced retry (`Fault`).
2. Underdamped: no rest while it swings, with T equal to its period too. Undamped: `NotAtRest`, State handed back.
3. Off: results and counts of a run without the argument.
4. Stopped inside a window and continued through a state file: the uninterrupted run.
5. Two elements: sweep against differences at a fixed stop; `equilibrium_gradient` close to it.
6. A small shell patch with chords and smooth contact; then the project 134 closure, `all` tier.

## 6. Decision points

| Id | Question | Options | Proposed |
| --- | --- | --- | --- |
| SR1 | What the tolerance is relative to | (a) the largest nodal displacement; (b) a length in model units | (a) as default 1e-3, (b) as a key: an objective's error is a length |
| SR2 | Stop before the end time too | (a) past only; (b) both | (a): output to the end time stays FEBio's; (b) saves time and can follow on the same test |
| SR3 | Loads past the end time | (a) refuse a load controller that changes after it; (b) hold every load at its end-time value | (a) first: no term changes. The closure's pressure curve is constant |
| SR4 | Rest never reached | (a) an error; (b) a warning | (a) |
| SR5 | The window T | (a) a share of the step's duration; (b) a time given | (a) 5 %, (b) as a key |
| SR6 | The valve objective: the end time or a settled state | End time: build only the record of e at the end, no added time; the gradient test stays on the sweep. Settled: build all of this; the test moves to the State at rest | The maintainer's |
