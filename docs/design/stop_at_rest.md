# A settled state

A run ends at the input's end time, as in FEBio, and that state is the default. A settled state is
asked for, and is the end of an ordinary FEBio input that this package writes and FEBio runs.

**Built** (`analysis/settle.py`): the check, the search and both written inputs; the check's line
after a run (SR8, `analysis/settled_line.py`). **Not built**: a command that writes a settled input,
keys of a run file. SR1, SR3, SR4 and SR7
to SR9 are decided as proposed.

## 1. Summary

- The need: the public mitral closure of model repository project 134 (`mitral_p2prolapse.feb`)
  still moves about 1 mm after its end time, more than a 1 % chord change moves it
  ([finding](../../findings/2026-11-30_equilibrate-mitral-closure.md)). Its mass damping stops
  velocities in a third of a millisecond; what is left is the creep of soft modes.
- FEBio has no stop at rest: a step ends at `m_tend` (`FEAnalysis::Solve`, FEBio develop `a2a2bdac`).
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
| (b) | The end time of the written input: `time_steps` of the last step raised | `write(..., settle="dynamic")` | The written input |
| (c) | A root of the static equations under the end loads: the static last step of the written input | `write(..., settle="static")` | The written input |

**The check**, `settled(system, state)`. One solve with the static tangent and the static residual
(no mass, no damping): the largest nodal move of that Newton step, a length. It estimates the
distance to the equilibrium to first order: right to 0.1 % near it, and far from it an overestimate
on the closure, 6.6 mm at its end time where the root is 1.1 mm away. It costs one factorization
and does not depend on the time step. A static stiffness that cannot be solved with is reported as
such. A force measure is small long before the state is near
([finding](../../findings/2026-11-30_equilibrate-stop-rule.md)). A system with dependent entries (a
rigid body with unknowns, a linear constraint) is refused: their move is not computed.

**After a run** of `python -m febio_warp run` whose last step is dynamic, one line says whether the
end is settled, how far from equilibrium it is, and how to ask for a settled input. Above `MAX_JUMP`
of the part's displacement the distance is too rough to print, and the line gives the movement
instead; a run file's record keeps it under `settled`, with `distance_is_rough`. The line comes when every file is written and changes no
result or exit code; a check that cannot be made is said in the line. The displacements of the last
interval are kept on the host for it, so it sees a swing. The FEBio-style command (`febio-warp -i`)
has no such line: its log and screen stay FEBio's. Tests: `tests/test_settled_line.py`.

One State cannot show a swing: a model that passes through its equilibrium at speed is near it.
Given the run's States, the check also reports the **movement**: the largest distance of any node,
over the States of the interval that ends there, from where it is at its end. At a crossing the
velocity is largest, so the movement is too. The interval is 5 % of the step's duration
(`INTERVAL`), in the search that of the step to be written: a swing through the equilibrium moves
at least 0.3 of its amplitude in it for a period up to the duration of the step, and less for a
slower one.

**Part by part.** Every length is taken for each part (`Mesh.blocks`) and compared with that part's
own largest displacement, so a small motion is not hidden by a large one elsewhere. Nodes whose every
component is prescribed are left out. A part that comes to rest where it started has no displacement
to take a share of: the error then names the length to give (`settle_length`, `jump_length`).

The movement is not known, and the State does not count as settled, where the States of every time
step of the interval are not given: one State alone, or those kept at must points. If the last time
step is longer than the interval, the State before it is used.

**The search**, once per model and not per evaluation: the input is run on, to at most `max_factor`
times the duration of its last step, and looked at in such intervals. The run is left and taken up
again at a State it reaches by itself, so no time step is clipped.

- (b): the first time at which the distance and the movement are both within `settle_tol`.
- (c): the static step that will be written is run from each such time. Taken is the second time in a
  row from which it converges to one State, within `settle_tol`, with the movement before it and the
  move of the static step both within `max_jump` (`MAX_JUMP`, 5 %; or `jump_length`), at an
  equilibrium that is not unstable.

**An unstable root is refused** (`unstable_directions`, `solvers/linear/inertia.py`): Newton finds an
equilibrium the motion only passes as readily as one it ends at. Counted are the eigenvalues of the
symmetric part of the exact static tangent, scaled to a largest entry of 1 in each row, below -1e-10:
the negative pivots of one symmetric factorization with that shift. On a GPU from cuDSS (its inertia,
which its documentation gives for the symmetric type, and its count of perturbed pivots); on the CPU
from SciPy's sparse LU with its pivots on the diagonal. With a perturbed pivot, one off the diagonal
or an inaccurate solve the count is "not known": the root is then taken, and `Written.unstable` is
None with the reason, never 0. None negative means stable. The reverse holds for a symmetric
tangent; a follower load that is not conservative can make a stable root be refused. At the root of
the closure (tangent asymmetric by 1e-4) the count is known, 0 at every shift from 1e-6 to 1e-12, and
the eigenvalue nearest zero is 2e-5.

That is a proposal. **The input to be written is then run from its start** and written only if its own
end meets the same conditions, so what `write` reports is what the file gives. If not, the search
goes on, twice as far each time. If none is found, `NotSettled` (SR4). `Written` has the check of that
run, and for (c) the largest move of the static step (`jump`). The cost is that of a second run: for
(b) twice the time steps of the written input, on the closure 710 in place of 355.

**Limits.** What is checked is lengths, and for (c) the stiffness at one State; neither proves that
the motion ends there. Not seen:

- flutter: an equilibrium with a stable stiffness that a non-conservative load makes oscillate;
- a wrong stable root, where two lie closer than `max_jump` or the model passes one slowly;
- stiffness lost just ahead of the State: contact about to lift off, a chord about to go slack;
- a material with history that still relaxes, under (b): slower than the interval shows;
- a part carried by a prescribed motion: its displacement is large, and so is its share;
- a swing slower than the step, less well.

An input is judged for the parameters it was written with. An optimization that changes them judges
again as they change: the line of SR8, with the jump and the stability for (c).

**The written input** is the original's text with these elements changed and nothing else:

- (b) and (c): `time_steps` of the last step.
- (c) only: a step is appended: `STATIC`, one time step, no time stepper, the last step's loads and
  boundary conditions repeated (nodal loads too), and its solver with its own `dtol`, `etol` and `max_refs`.
- (c) only: a `mass damping` load of the whole model is declared in each of the original's steps
  instead, since in a static step it would hold a force from the last velocity
  ([steps.md](steps.md), section 13). In its static steps too, so that the original part of the run
  does not change.
- (c) only: the appended step has `symmetric_stiffness` 0 on a pressure load, without which Newton
  converges only linearly there, and `non-symmetric` on its solver, since FEBio keeps one triangle of
  a symmetric matrix. A pressure of the whole model is therefore declared in each step too.

Refused, for both: a load controller that changes after the original end time (SR3), and a last
step that is static. Refused for (c): material history, sticky contact or friction, and an
interface, constraint or `relative` condition declared in the last step.

**The State an objective reads** is the end of a run of the written input from its start. With history (a superelastic
frame in a vessel) only (b) is offered: the settled state is the path's.

## 4. Gradients

| | Gradient | Cost | Note |
| --- | --- | --- | --- |
| (a) | Reverse sweep over the run (`run_gradient`) | About half a run | Depends on the convergence tolerance of the run |
| (b) | The same, over the longer run | In proportion to its time steps, 1.8 times (a)'s on the closure | The end time is in the input: no stopping time depends on a parameter |
| (c) | `parameter_gradient` at the static State | One factorization, one solve per output | With the damping out of the step the static residual reads no earlier State, so the sweep adds nothing |

**The pressure at (c).** Each step has a load of its own, so a parameter of its own: the State is a
root under the appended step's pressure, whose gradient is under that name,
`<load> #2.pressure` for an input of one step (`#3` for one of two, and so on), and the gradient of
the dynamic steps' is zero. The
gradient of the one pressure of the original input is the sum over the names; for a difference, all
of them are changed. A helper that adds them up is not built.

**The standing test of the valve gradient.** First (a): the sweep against central differences of
whole runs, at a tight `dtol` and `etol` and on a fixed time grid, both stated. With (c): the
gradient at the root against differences of runs of the written input. With (b): its gradient
against (c)'s.

## 5. Tests

`tests/test_settled_state.py`; inputs and FEBio's results in `references/settled_state`. The
reference is FEBio develop at `a2a2bdac` with MKL Pardiso, for the contact `contact="febio-dev"`; the
closure keeps the smooth form. The comparison is of end states: they agree to 1e-12 of the largest
displacement. FEBio 4.13.0 (`e4df3f8`) ends the block's inputs in the same static state and within
2e-9 in the dynamic one, with over twice the iterations: `95263fa` corrected the stiffness of mass
damping after it.

1. One hex8 with mass damping, not settled at its end time: the check against the closed form; a
   swing that is not accepted; both written inputs, with the load for the whole model and in its
   step, run by FEBio and by this code.
2. A shell fold with chords and contact: the same; (c)'s gradient, one chord
   slack, against the sweep and differences of whole runs.
3. Two shallow bars that snap through, from whose first intervals the static step goes to a root 1e5
   away: (c) ends where the motion does, in FEBio too, or is refused; near the
   snap load, the unstable root is refused. The count alone: `tests/test_inertia.py`.
4. A time stepper: the end judged is that of the written input. What a written input changes, and
   each refusal.
5. The project 134 closure, `all` tier: the search, both written inputs, the gradients.

On the closure (b) ends at 0.0355 s and (c) after a dynamic step to 0.0245 s, for an original end
time of 0.02 s. The States are 0.0017 mm apart, as the check at (b) says; the gradients of the two
agree to about 1.5 % (leaflet constants, `A1` rest lengths), and (c)'s for `c1` with differences of whole
runs to better than 1e-3.

The gradient of the soft contact area at the settled state holds for small changes only: it equals
differences of static solves at a relative step of 1e-4, and at 1 % the contact set changes and the
difference is 11 % (pressure) to 31 % (a rest length) smaller.

## 6. Not taken

| Option | Why not |
| --- | --- |
| A run that stops itself past the end time | No FEBio input gives its state |
| A settle stage off the physical path (less damping, larger steps) | Can end at another root; wrong with history |

## 7. Decision points

| Id | Question | Options | Decision |
| --- | --- | --- | --- |
| SR1 | `settle_tol` | (a) a share of the largest nodal displacement; (b) a length | (a) at 1e-4, (b) as a key |
| SR2 | Dropped: a run never stops before its end time | | |
| SR3 | Loads after the original end time | (a) refuse a controller that changes; (b) hold every load | (a) |
| SR4 | Not settled within `max_factor` | (a) an error; (b) a warning | (a) |
| SR5 | Dropped: there are no windows | | |
| SR6 | The default state | (a) the end time; (b) settled | (a): results compare with FEBio from the input |
| SR7 | Which settled states to build | (b), (c), or both | Both, (b) unless (c) is named. (b) is one changed number and serves history; (c) is a root with a one-solve gradient |
| SR8 | When the check is reported | (a) on request; (b) by the command after every dynamic run | (b), in our log only |
| SR9 | How the input is written | (a) the original's XML edited; (b) `write_feb` of the model | (a): nothing else can change |

The row of [beyond_febio.md](beyond_febio.md) comes with the code.
