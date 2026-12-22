# A settled state

**A proposal: nothing here is built.** A run ends at the input's end time, as in FEBio, and that
state is the default. A settled state is asked for, and is the end of an ordinary FEBio input that
this package writes and FEBio runs.

## 1. Summary

- The need: the public mitral closure of model repository project 134 (`mitral_p2prolapse.feb`)
  still moves about 1 mm after its end time, more than a 1 % chord change moves it
  ([finding](../../findings/2026-11-30_equilibrate-mitral-closure.md)). Its mass damping stops
  velocities in a third of a millisecond; what is left is the creep of soft modes.
- FEBio has no stop at rest: a step ends at `m_tend` (`FEAnalysis::Solve`, FEBio 4.13.0 `e4df3f8`).
  So nothing here ends a run by a test.
- Three states: (a) the end time; (b) a longer end time; (c) a static step after the dynamic one.
  Any dynamic run can report how settled its end is.

## 2. How it runs

```mermaid
flowchart LR
    I["input"] --> A["run: state (a)"]
    I --> S["search"] --> W["written input, (b) or (c)"]
    W --> R["run here: the state read"]
    W --> F["run by FEBio"]
```

## 3. Design

| | What defines the state | Asked for | FEBio runs |
| --- | --- | --- | --- |
| (a) | The input's end time | The default | The input |
| (b) | The end time of the written input: `time_steps` of the last step raised | `settle="dynamic"` | The written input |
| (c) | A root of the static equations under the end loads: the static last step of the written input | `settle="static"` | The written input |

**The check.** At a State of a dynamic step, one solve with the static tangent and the static
residual (no mass, no damping): the largest nodal move of that Newton step, a length. It estimates
the distance to the equilibrium to first order and overestimates far from it: 3.67 mm on the
closure at its end time, 1.1 mm from the root
([finding](../../findings/2026-12-22_static-finish-mitral-closure.md)). It costs one factorization
and does not depend on the time step. A singular static stiffness is reported as such. A force
measure is small long before the state is near
([finding](../../findings/2026-11-30_equilibrate-stop-rule.md)).

**The search**, once per model and not per evaluation: the input is run on, to at most `max_factor`
times its duration, with the check at intervals. For (b) it takes the first checked time within
`settle_tol`, rounded up to a whole count of `step_size`. For (c) it takes the first at which
`equilibrate(method="static")` converges, and one interval more. If none is found, an error (SR4).

**The written input** is the original's XML with these elements changed and nothing else:

- (b) and (c): `time_steps` of the last step.
- (c) only: a `mass damping` load is declared in each dynamic step and no longer for the whole
  model, since in a static step it would hold a force from the last velocity
  ([steps.md](steps.md), section 13). A step is appended: `STATIC`, one time step, no time
  stepper, the last step's loads repeated, its own `dtol`, `etol` and `max_refs`, and
  `symmetric_stiffness` 0 on a pressure load, without which Newton converges only linearly there.

Refused, for both: a load controller that changes after the original end time (SR3). Refused for
(c): material history, sticky contact or friction, and an interface, constraint or `relative`
condition declared in the last step.

**The State an objective reads** is the end of a run of the written input from its start, not a
State of the search: a continued run clips a time step where it stops.

**How it is asked for.** `settle.write(input, output, settle=...)` and a command; the written input
is then run as any input. The check: `settled(system, state)`, and a line of the command's summary
(SR8). With history (a superelastic frame in a vessel) only (b) is offered: the settled state is
the path's.

## 4. Gradients

| | Gradient | Cost | Note |
| --- | --- | --- | --- |
| (a) | Reverse sweep over the run (`run_gradient`) | About half a run | Depends on the convergence tolerance of the run |
| (b) | The same, over the longer run | 1.9 times (a)'s on the closure | The end time is in the input: no stopping time depends on a parameter |
| (c) | `parameter_gradient` at the static State | One factorization, one solve per output | With the damping out of the step the static residual reads no earlier State, so the sweep adds nothing |

**The standing test of the valve gradient.** First (a): the sweep against central differences of
whole runs, at a tight `dtol` and `etol` and on a fixed time grid, both stated. With (c): the
gradient at the root against differences of runs of the written input. With (b): its gradient
against (c)'s.

## 5. Tests proposed

`tests/test_settled_state.py`, small generated inputs with FEBio references. An input with the
contact potential is compared with FEBio develop, whose law has the reference weights
([contact_in_run.md](contact_in_run.md), K7), never with 4.13.0:

1. One hex8 with mass damping and a step load, not settled at its end time. The check against the
   closed-form distance. The written (b) and (c) inputs run by FEBio and by this code: end
   displacements agree, (c) is the static solution, (b) is within the check's value of it.
2. A written input differs from its original only in the elements of section 3; each refusal.
3. A shell patch with a slack chord: (c)'s gradient against differences.
4. The project 134 closure, `all` tier: the search, both written inputs, the gradients.

## 6. Not taken

| Option | Why not |
| --- | --- |
| A run that stops itself past the end time | No FEBio input gives its state |
| A settle stage off the physical path (less damping, larger steps) | Can end at another root; wrong with history |

## 7. Decision points

| Id | Question | Options | Decision or proposal |
| --- | --- | --- | --- |
| SR1 | `settle_tol` | (a) a share of the largest nodal displacement; (b) a length | Proposed: (a) at 1e-4, (b) as a key |
| SR2 | Dropped: a run never stops before its end time | | |
| SR3 | Loads after the original end time | (a) refuse a controller that changes; (b) hold every load | Proposed: (a) |
| SR4 | Not settled within `max_factor` | (a) an error; (b) a warning | Proposed: (a) |
| SR5 | Dropped: there are no windows | | |
| SR6 | The default state | (a) the end time; (b) settled | (a): results compare with FEBio from the input |
| SR7 | Which settled states to build | (b), (c), or both | Proposed: both; the check and (b) first. (b) is one changed number and serves history; (c) is a root with a one-solve gradient |
| SR8 | When the check is reported | (a) on request; (b) by the command after every dynamic run | Proposed: (b), in our log only |
| SR9 | How the input is written | (a) the original's XML edited; (b) `write_feb` of the model | Proposed: (a): nothing else can change |

The row of [beyond_febio.md](beyond_febio.md) comes with the code.
