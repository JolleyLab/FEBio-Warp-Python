# A settled state

**Decided (SR6, SR7); nothing here is built.** An objective should read a settled state, not a transient:
a root of the static equations under the loads of the end time, reached by letting the run go on
and finishing with a static solve.

## 1. Summary

- The need: the public mitral closure of model repository project 134 (`mitral_p2prolapse.feb`)
  still moves 0.6 to 0.9 mm past its end time, more than a 1 % chord change moves it
  ([finding](../../findings/2026-11-30_equilibrate-mitral-closure.md)).
- Why it moves: its mass damping, `C` 3000 per second, stops velocities in a third of a
  millisecond. What is left is creep: a mode of frequency w settles in a time C / w^2, so modes
  below about 60 Hz have not settled at 0.02 s. A slow decay, not a swing, in soft modes.
- `settle(system, state)`, a stage after `run`, which is not changed. Off unless asked for.
- FEBio has no counterpart: its step ends at `m_tend` (`FEAnalysis::Solve`, FEBio 4.13.0 `e4df3f8`).
  The row of [beyond_febio.md](beyond_febio.md) comes with the code.

## 2. How it runs

```mermaid
flowchart LR
    A["run, unchanged"] --> B["one window T more"]
    B --> C{"history?"}
    C -- no --> D{"static finish converges?"}
    D -- no --> B
    D -- yes --> E["a root"]
    C -- yes --> G{"rest gate"}
    G -- no --> B
    G -- yes --> F["State at a fixed time"]
```

## 3. Design

**Going on.** Each window is `run(system, start=state)` with the record's `step_end` moved by T, so
the time stepper, retries, restart records and `on_state` are the run's own, and a stopped settle
continues as a run does. `dtmax` is its value at the end time; no must points follow. The last step
only. A load controller that changes after the end time is refused (SR3). The run's results and
FEBio files are untouched.

**The rest gate**, for a model with history. Window ends are t_k = t_end + k T. d_k is the largest nodal |u(t) - u(t_(k-1))|
over the displacement entries and every converged State t of window k; r_k = d_k / d_(k-1); the
travel to come is estimated as e_k = d_k r_k / (1 - r_k), the tail of a geometric series. The gate
is met when r_k < 1 and e_k <= `rest_tol` U_k at two window ends running, U_k the largest nodal
|u(t_k)|.

- The largest node: a sum hides a moving free edge and changes with the mesh.
- Every State of a window of fixed time: a swing whose period divides T is seen, and a cut step, a
  retry or one small step changes little.
- e_k is exact for one decaying mode and low while faster modes still count; r_k then rises, which
  the second window sees. An underdamped model decays unevenly and e_k is rough there.
- A distance, not a force ([finding](../../findings/2026-11-30_equilibrate-stop-rule.md)).

**The static finish**, for a model without history: `equilibrate(state, method="static")`, built,
tried after each window with no gate before it. An attempt from too far fails at its first step
(the contact step limit), which costs one factorization; the stage then goes on another window, to
`rest_max`. The closure fails at its end time and converges from 2.8 ms later, 0.48 mm away
([finding](../../findings/2026-12-22_static-finish-mitral-closure.md)). It has its own tolerances
and iteration limit, and the pressure stiffness unsymmetrized: with the input's symmetrized one
Newton converges only linearly. With contact or slack chords there can be several roots; the run's
path picks one, and the State records how far the finish moved.

**With history** (a superelastic frame, sticky contact, friction) the settled state is the path's
and `equilibrate` refuses: the stage ends at the gate, or after a fixed number of windows (`until`).

**Never settled.** After `rest_max`, `NotSettled`, a `SolveError`, with the last State handed back.

**Both states.** `settle` hands back the settled State and the State at the end time it started
from, with the largest nodal distance between them, so a result can be held against a FEBio run of
the input. For a FEBio run near the settled state, the input is given a longer end time.

**What the State records.** `State.restart.rest`, an optional key of the state file: the end time,
T, `rest_tol`, d_k, r_k, e_k, U_k, windows, `rest_measures`, `root`, the finish's largest move.

**How it is asked for.** `settle(system, state, ...)`; a `[settle]` table of a run file; `--settle`
on the command line.

## 4. Gradients

- **A root** (`root` true): the objective is a function of the equilibrium, and no time enters.
  `equilibrium_gradient` is its gradient, in one factorization and one solve per output, with no
  reverse sweep. The check is by differences of the equilibrium solved
  again from the root with a parameter moved (`check_equilibrium_gradients`, which must call
  `equilibrium_gradient` for a State of a dynamic step). A later parameter change is `equilibrate`
  from the root.
- **Not a root**: the stopping time is a whole number of windows, so piecewise constant in the
  parameters. Between its jumps the reverse sweep over every State (`run_gradient`) is exact; at a
  jump the objective steps by at most the remaining travel. Differences of whole runs hold fixed
  the time grid ([sensitivity.md](sensitivity.md), section 15), the number of windows (`until`),
  the tolerances and both deterministic modes.
- A soft static stiffness makes large gradients: the model's, not an error.

## 5. Options weighed

Recorded on the closure: 814 iterations to the end time, 1,314 with settling, 133 for `equilibrate`
from a settled base.

| Option | Cost | Why not alone |
| --- | --- | --- |
| Windows only | About 500 iterations more; a sweep over more States | Not a root; the stopping time enters the objective |
| A stage off the physical path (less damping, larger steps) | Could cut the 500: creep is faster with less `C` | Can end at another root; wrong with history; paid once per base |
| `equilibrate` dynamic, as built | The same 500 | Force test, fixed step, no retry, loads follow their curves |
| `equilibrate` static with step cutting, from the end time | Unknown | The static step moved a node 3.7 mm even from a settled base; not built |
| Windows, then a static finish | 140 or fewer, then 13 | Proposed; SR7 |

## 6. Tests proposed

1. One damped mass on a spring: e_k and the root against the closed form; the same stop at half
   the time step and with a forced retry (`Fault`). Underdamped: no gate while it swings. Undamped:
   `NotSettled`. Stopped in a window and continued through a state file.
2. Two elements: `equilibrium_gradient` at the root against differences of the equilibrium; with
   history, the sweep against differences at fixed windows.
3. A small shell patch with chords and smooth contact; then the project 134 closure, `all` tier.

## 7. Decision points

| Id | Question | Options | Proposed |
| --- | --- | --- | --- |
| SR1 | The gate is relative to | (a) the largest nodal displacement; (b) a length | (a) at 1e-3; (b) as a key |
| SR2 | Stop before the end time too | (a) no; (b) yes | (a): the run stays FEBio's |
| SR3 | Loads past the end time | (a) refuse a controller that changes; (b) hold every load | (a) first: no term changes |
| SR4 | Never settled | (a) an error; (b) a warning | (a) |
| SR5 | The window T | (a) a share of the step's duration; (b) a time | (a) 5 %; (b) as a key |
| SR6 | The valve objective | (a) the settled state, with the State at the end time kept beside it; (b) the end time | Settled: (a). Published FEBio closures state a steady state as the aim and stop at a fixed time |
| SR7 | Settled, without history | (a) a root by a static finish; (b) the State at the gate | Settled: (a). It converges on the closure, and the gradient there agrees with differences |
