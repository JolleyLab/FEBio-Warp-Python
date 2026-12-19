# Starting a run from a given state (FEBio's restart)

First template for discussion, November 30, 2026 (v0.1). Nothing here is settled.

**v0.2, December 17, 2026.** [Section 10](#10-a-failed-time-step-and-its-retry): a failed time step attempt returns every term to the last converged state in one place, whatever failed; the prestrain constraints return to their corrections of the last converged state; a State inside a step where a term with history does not act keeps that term's history when it acts again later; a failure made on request for the tests. Sections 1 to 9 are as in v0.1.

**v0.3, December 17, 2026.** [Section 11](#11-what-a-run-hands-back): every exit of a run hands back its last converged State, with a restart record made at every converged time step; the counts of each step; a callback with each converged State; no list of States without `keep_states`; the command line writes the last State of a run that stops as `<output stem>.failed.npz`.

**v0.4, December 17, 2026.** [Section 12](#12-the-state-file-and-restart-from-the-command-line): the state file of version 2 (written whole or not at all, a fingerprint of the structure it fits, provenance), `--dump` and `--restart` on the command line and in a run file, and steps added after a State's.

**v0.5, December 18, 2026.** [Section 13](#13-standing-tests-and-the-restart-sweep): a restart test for every term with history, a guard that keeps the list of the retry and restart tests whole, the restart sweep over every small input and suite problem, and its findings.

**Design and first implementation.** Sections 1 to 8 are the design, written before the code. [Section 9](#9-what-was-built-and-measured) says what was built from it and what was measured.

**Scope.** Continuing a run from a converged state, as FEBio's restart does; and, as an addition FEBio does not have in this form, solving again from a converged state after a parameter of the system was changed. Out of scope: FEBio's binary dump file as a format, adding analysis steps at a restart, a restart from a state that did not converge.

**Why.** (1) Restart is a FEBio feature, so continuing a run belongs here. (2) A study that changes a parameter a little and solves again (a fit by gradients, a sweep) need not repeat a long dynamic closure from the open valve each time: it can start from the last converged state and find the equilibrium of the changed model in a few Newton iterations. (3) A simulation of a change to a valve starts from the closed, loaded state of the valve before the change.

**The rule followed.** FEBio decides what a restart means and what it may change. The internals are arranged for Warp: the solution is a `State` apart from the model ([steps.md](steps.md)), so a restart is a run that is handed a State, and no copy of the model is needed.

**What this rests on.** The Restart sections of the FEBio User Manual (the command line options `-dump` and `-r`, and the restart input file), and FEBio's source at `e4df3f8` (4.13.0): `FEBioLib/FEBioRestart.cpp`, `FEBioLib/FEBioModel.cpp` (`DumpData`, `Serialize`), `FEBioLib/cmdoptions.cpp`, `FEBioXML/FERestartImport.cpp`, `FECore/FEModel.cpp` (`Solve`, `Implementation::Serialize`), `FECore/FEAnalysis.cpp` (`Solve`, `Serialize`), `FECore/FETimeStepController.cpp`, `FECore/FENode.cpp`, `FECore/FESolver.cpp`, `FECore/FENewtonSolver.cpp`, `FECore/FENewtonStrategy.cpp`, `FEBioMech/FESolidSolver2.cpp`. No FEBio restart was run for this note. Everything below about FEBio is our reading of the source, not a statement from the FEBio team, and where the source and this note disagree the source is right.

## 1. Summary

- **FEBio's restart is the whole model written to a file and read back.** The dump is written after a converged time step; a restart reads it and calls the same `Solve` that a run calls, which goes on from the step and the time in the file. A restart input may change a few controls of the current step, redefine load curves and add steps.
- **Here the model stays in memory and only the solution is handed over.** `run(system, start=state)` continues from a State that an earlier `run(..., keep_states=True)` of the same system kept. The State carries what FEBio's dump carries of the solution; the model, the mesh, the materials and the load curves are the system's and are not copied.
- **What is not in the State is recomputed, as in FEBio where FEBio recomputes it**: stresses and other point data, the contact pairing, the stiffness and its factors, the updates of a quasi-Newton strategy.
- **Solving again after a parameter change is an addition** (`equilibrate`): a Newton solve at the time of the given state, with the system as it now is. FEBio's restart continues the same model; its restart input cannot change a material or a geometry parameter.
- **The two agree with a run from the start when the problem has one equilibrium, and can differ when it has several** (contact, members that go slack, attachments). Section 6 says when.

## 2. What FEBio does, by our reading

**Writing.** `FEBioModel::DumpData` is called on the callbacks of a run. With dump level `FE_DUMP_MAJOR_ITRS` (the command line option `-dump`, or `-dump=1`) it writes after every converged time step, or every `dump_stride` of them; with `FE_DUMP_STEP` at the end of each analysis step; with `FE_DUMP_MUST_POINTS` at must points. Each write replaces the file, so one dump holds one state: the last one written. In `FEAnalysis::Solve` the callback comes after the count of completed time steps is raised and before the time step controller chooses the next step size.

**What the dump holds.** `FEModel::Implementation::Serialize` streams, in this order: the module name, the time information (current time, time increment), the degrees of freedom, global constants and data, the mesh (every node with its current position and acceleration, its previous position, velocity and acceleration, its reaction force, its values of all degrees of freedom now and at the previous step, and its equation numbers), the materials, the domains (with the state of every material point), boundary conditions, loads, initial conditions, contact interfaces, nonlinear constraints, the index of the current step, every analysis step, linear constraints, mesh data, and last the load controllers and parameters. An analysis step (`FEAnalysis::Serialize`) writes its type, whether it is active, `time_steps`, the final time, the initial and current step size, its start and end time, its counters (among them `m_ntimesteps`, the time steps completed), its plot settings, its solver and its time step controller. The controller writes its retry count, the must-point curve and the index of the next must point, the retry decrement `m_ddt` and the previous step size `m_dtp`. The solver (`FESolidSolver2::Serialize` and its bases) writes its counters (`m_niter`, the iterations of the last time step, among them), `alpha_f` and `alpha_m`, the total and incremental displacement vectors, the arc-length data and the rigid solver. The quasi-Newton strategy writes its update count `m_nups`.

**What the dump does not hold, as far as we can see.** The stiffness matrix and its factors, and the update vectors of BFGS or Broyden. The flag that forces a reformation (`m_bforceReform`) is set when a solver object is made, and a restart makes the objects again, so the first time step after a restart starts with a reformation.

**Reading.** `febio4 -r file`: a name that ends in `.dmp` (or has no extension) is read as a dump; any other name is read as a restart input, an XML file with the root `febio_restart` whose first element `Archive` names the dump. After the dump is read the restart input may give:

| Section | What it may change |
| --- | --- |
| `Control` | Of the current step: `time_steps`, `final_time`, `step_size`; of its time stepper `max_retries`, `opt_iter`, `dtmin`; `plot_level`, `plot_stride`; the parameters of its solver. Any other tag is an error. The current step size is set to `step_size`; the end time of the step is not recomputed from the new values (the line is commented out in `FERestartControlSection::Parse`) |
| `LoadData` | Load controllers, which may be redefined by id |
| `Step` | New analysis steps, added after the existing ones and initialized |

**Continuing.** `FEBioRestart::Run` calls `FEModel::Solve`. Its loop starts at the current step and not at the first; a step that is already active is not activated again. If the model was solved to its end, reading the dump moves to the next step (one a restart input added). `FEAnalysis::Solve` initializes the solver again (`InitSolver`: the equations are numbered and the total displacement gathered from the nodes; for a dynamic step no initial accelerations are solved for, since the time is not zero), and, when time steps were already completed, asks the time step controller for the next step size with the iteration count of the last time step, which is the call the run would have made right after the dump was written. The log file is opened for appending and the plot file is continued.

**So a FEBio restart repeats the run** in everything the dump holds: displacements, velocities, accelerations, material point state, contact state, time, step, the state of the time step controller. It does not repeat it in the Newton strategy: with BFGS or Broyden the run would have gone on with the factors and updates it had, and the restart reforms. The converged states then agree within the convergence tolerances, and iteration counts, and with them automatic step sizes, can differ. We have not run this; it follows from what `Serialize` writes.

## 3. What a state has to carry here

A `State` ([assembly/system.py](../../src/febio_warp/assembly/system.py)) holds the time, the displacement of every entry of the field table, for a dynamic step the velocity, the acceleration and the acceleration the inertial force acts on, the time increment that led to it, and the index of its analysis step. To continue a run exactly, more is needed, by kind of run:

| Case | Carried with the State | Recomputed at the restart |
| --- | --- | --- |
| A static step | `time`, `u`, `step`; the time steps completed in the step (FEBio's `m_ntimesteps`, which numbers the states that follow); the end time of the step | Stresses and all point data (the materials here have no history: the first update of the next time step evaluates them from `u`); the prescribed values and the loads (functions of the time through the load curves) |
| A dynamic step | Also `v`, `a`, `a_mass` and `dt` | The mass (from the parameter arrays); the mass damping factor (a load curve value) |
| The automatic time stepper | The previous step size `dtp`, the retry decrement `ddt`, the index of the next must point and whether the state is at one; the Newton iterations of the last time step, from which the controller chooses the next step size (FEBio: `m_niter`) | The next step size, by the same call a run makes after a converged time step |
| Contact potential, `sliding-elastic` (penalty) | Nothing: neither keeps anything from one converged state to the next | The pairing and the projection, at the first update |
| `sticky` | Which facet each primary node is attached to and where on it. This is history: a node attaches when it comes within `snap_tol` and stays attached | Nothing |
| A beam (`linear-beam`) | The rotation and the curvature of every integration point at the converged state (FEBio's `FEElasticBeamMaterialPoint`), which the next time step takes as R_p; on the State, the folded totals of the nodal rotations a time step starts from and, in a dynamic step, the rotation each node turned by in the time step | The strains, forces and moments of the points |
| A prescribed condition with `relative`, declared in a step | The displacement its components had where the step started (FEBio's `m_rval`). It is taken when the step is entered, so a run that continues inside the step needs it with the state | Nothing |
| Full Newton (`nonlinear="newton"`, or an input with `max_ups` 0) | Nothing | The tangent and its factors, as in every iteration |
| `nonlinear="input"` (BFGS, Broyden, modified Newton) | Nothing, as FEBio by our reading | The first time step reforms, where the run might have kept factors and updates. Converged states agree within the convergence tolerances; iteration counts and automatic step sizes can differ |
| `nonlinear="reuse"`, `linear_solver="cudss-reuse"` | Nothing | Kept factors serve as a preconditioner only; the first solve factors |
| Rigid bodies moved by the input, prescribed displacements | `step` and `time`: the motion is a function of both, also for a `relative` condition, whose reference is taken from the schedule of the input and not from the solution | The positions of the rigid nodes |
| Several steps | The index of the step. A State at the end of a step continues with the next step, which is entered as in a run: its terms are activated, and components a fixed condition has just taken are brought to zero in its first time step | The mask and the acting terms (`System.set_step`) |

Nothing else was found that a term keeps between converged states. A term that gets history later (friction, augmented Lagrangian multipliers, a material with internal variables) must add it to what it gives the State, through the two calls of section 4.

## 4. Proposed

```mermaid
flowchart LR
    run1["run(system, keep_states=True)"] --> states["States, each with its restart record"]
    states --> cont["run(system, start=state)<br/>continues to the end (FEBio's restart)"]
    states --> eq["change a parameter array, then<br/>equilibrate(system, state) (addition)"]
    eq --> cont
    states --> file["write_state / read_state<br/>(this package's own file)"]
    file --> cont
```

1. **A restart record on every kept State** (`State.restart`, a `RestartRecord`): the time steps completed in the step, the iterations of the last one, the end time of the step, the values of the time step controller, and the history of each term that has any. It is taken where FEBio writes its dump: after the time step converged and before the controller chooses the next step size. Small: a few numbers, and for `sticky` two host arrays per interface.
2. **`run(system, start=state)`** continues to the end of the model's steps. It sets the system to the step of the state, gives the terms their history back, restores the controller and asks it for the next step size as FEBio does at a restart, and goes on. The step is not activated again. The Results hold the states after the start (FEBio appends to its plot file, which already has the state of the dump).
3. **Two calls on a term**: `restart_data()` returns what the term must keep with a converged state, or None; `set_restart_data(data, state)` puts it back. `sticky` has its attachments and the beam its point rotations and curvatures. The offsets of `relative` conditions are in the record too, from the field table (`FieldTable.offsets`, `set_offsets`), since no term owns them.
4. **`equilibrate(system, state)`** solves for equilibrium at the time of `state` with the system as it now is, starting from `state`. It returns a State with the same restart record, so a run can continue from it.
    - For a state of a static step: Newton from `u`, with the settings of that step.
    - For a state of a dynamic step, two methods. `"static"`: Newton on the static equations (no inertia, no mass damping), which returns a state at rest. `"dynamic"`: the step goes on past its end, in time steps of the size that led to the state, with the loads following their load curves beyond the end of the step (FEBio's default `extend` is `CONSTANT`, which holds them), until the unbalanced force has fallen to `rest_tol` times what it was at the start, or a number of time steps is reached. (As first written the test was an absolute level on the forces of the motion. On the open mitral closure that was met after one time step: with mass damping a small unbalanced force moves the model slowly for a long time. Section 9.)
    - **At rest** is measured, not assumed: `rest_measures(system, state)` gives the largest velocity and acceleration, the norm of the inertial and damping forces relative to the norm of the internal forces (`motion`), and the norm of the static residual on the same scale (`imbalance`, which after a parameter change also holds the change). `motion` decides: `method="auto"` takes `"static"` when it is below `rest_tol` and `"dynamic"` otherwise. A static solve from a state that is not at rest still finds an equilibrium of the changed model; what it then does not stand for is the end state of the full dynamic run, which is not at rest either.
5. **A file of this package's own** for one State with its record: a NumPy `.npz` archive with a format name and version, the arrays, and the record. Not FEBio's dump: that is a stream of FEBio's own objects in the order of their classes, with no published layout, and it holds the model, which here stays in the input file. A later process reads the input, builds the system and reads the State.
6. **What a restart may change.** FEBio's list (section 2), through the model the system holds: the `Control` of a step is read when the step starts or is continued, and a load controller's points when a time is solved. So editing `system.model` between two runs does what a restart input does for `Control` and `LoadData`. One difference: here the end time of a continued step is the one of the record, which is what FEBio keeps too (it does not recompute the end time), so `time_steps` and `step_size` changed at a restart move the step size and not the end of the step. Adding steps needs a new system, since the field table and the activity of the terms are built for the steps of the model; a State of the old system fits the new one when the nodes and their variables are the same. Not built.

## 5. Gradients

- **The static adjoint needs a converged state and nothing of the path to it.** `parameter_gradient(system, state, dJ_du)` linearizes at the state it is given. A state from `equilibrate` is a converged state of the current system, so the gradient at it is the gradient of the output at that equilibrium, however the state was reached. A fit can therefore go: change the parameters, `equilibrate` from the last state, `parameter_gradient`, repeat. What the gradient does not see is section 6: where the equilibrium reached depends on the path, it is the gradient at the equilibrium that was reached.
- **The reverse sweep over a dynamic run** (`run_gradient`, [sensitivity.md](sensitivity.md)) goes back through a list of States, each linearized with the State before it. For a continued run the list is the states up to the start followed by the states of the continuation; the sweep does not know the run was interrupted, provided the parameters were the same in both parts. A sweep over the continuation alone gives the gradient with the start state held fixed, which leaves out the dependence of the start state on the parameters. For a start state that is an equilibrium, that part is one static adjoint solve at the start state with the seed the sweep arrives with; joining the two is not built. With a material that has history it is refused (December 17, 2026, D9 of Handoff BG): a continued run starts from history restored by value from the restart record, a new array the sweep cannot carry the derivative back through, and a State read from a file holds none, so before the refusal a list across a restart raised that a state was missing and a list with a State from a file gave a gradient that left out the time steps before it. `run_gradient` now raises `NotImplementedError` naming the term and saying to run the model again from its start with `keep_states=True` when the list does not start at time zero, or when the history a State started from is not the array the State before it ended with but has the values a restart record kept (`tests/test_history_adjoint.py`, `AcrossARestart`). Making it work is decision G3 of that handoff.
- **The gradient at a dynamic end state that is at rest needs the static tangent** (added November 30, after a measurement on a shell valve with truss chords was reported to this thread: at a settled end state the static adjoint and the sweep disagreed, cosine 0.78 and a norm ratio of 0.05). The cause is in this code, not in the idea. `adjoint_solve` linearizes the system as it is set, and in a dynamic step `System.tangent` is the tangent of the time step: K + alpha_m M / (beta dt^2), plus the mass damping part. That is the right matrix for one step of the reverse sweep, which is what it was built for. For an equilibrium it is the wrong one: at rest u_end(p) solves the static equations, so d u_end / dp = K^-1 dR/dp with the static stiffness K, and the mass term, which is large for a small dt, shrinks the gradient. The package can form the static tangent today: with the system's time integration set aside and a State without velocity and acceleration, `System.tangent` adds no mass and `System.residual` no inertial or damping force. `equilibrium_gradient(system, state, dJ_du)` ([sensitivity/adjoint.py](../../src/febio_warp/sensitivity/adjoint.py)) does that around `parameter_gradient`; it is a wrapper, not new gradient code. It replaces the sweep over a closure by one adjoint solve when three things hold: the run is at rest at the state (`rest_measures`; what is left of the motion is the size of the error), the static stiffness is not singular there (a slack chord that alone holds a junction, a part that only inertia holds), and the end state does not depend on the path (section 6: with contact the sweep carries the history of the pairing along the run, and the static adjoint sees only the pairs of the end state; where the equilibrium is the same these agree, where the path chose it they need not). Mass and mass damping have no gradient at an equilibrium. A state returned by `equilibrate` for a dynamic step is used the same way, through `equilibrium_gradient`.

No other gradient code is proposed. Two tests: `parameter_gradient` at a re-equilibrated static state against central differences taken through `equilibrate`; and, on a small dynamic case that comes to rest, `equilibrium_gradient` against the reverse sweep and against central differences of whole runs, with the adjoint of the time step's tangent shown to be another number.

## 6. Path dependence

`equilibrate` from a state and a run from the start find the same state when the changed model has one equilibrium at that load. They can find different ones, both converged, when it has several:

- **Sticky contact.** A node that attached on the way stays attached, so the end state depends on when it attached. After a parameter change, `equilibrate` keeps the attachments of the given state; a run from the start may attach other nodes, or the same ones elsewhere.
- **Tension-only members and contact with a gap.** With a spring or truss that carries nothing when slack, or surfaces that may or may not touch, more than one configuration can balance the same load (a snap-through between a state with a member taut and one with it slack is the simplest case). Newton from the old state stays on the branch of the old state where that branch still exists; a run from the start follows the load history and may arrive on another.
- **A slack member has no stiffness**, so a static solve from a state in which a chord is slack and its junction is held by nothing else can fail where the dynamic run, which has mass, passes. The run path names this cause in its error (`slack_junction_note`).
- **Dynamics.** A dynamic end state is not an equilibrium unless the run came to rest. Section 4, point 4.

Section 9 has an example found on a small case.

## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| RS1 | The interface of a continued run | (a) `run(system, start=state)`. (b) A function of its own (`restart(system, state)`). (c) A system method | (a): a restart is the same loop from another place, as in FEBio, where `Solve` serves both | MJ |
| RS2 | Where the restart record lives | (a) On the State (`State.restart`). (b) A list beside the States. (c) On the system | (a): a State is then enough to continue, in memory or from a file. The record is small | MJ, Warp team |
| RS3 | The Newton strategy at a restart | (a) FEBio's by our reading: a new strategy, the first time step reforms. (b) Carry the strategy object in memory, so a continued BFGS run repeats the run's iterations | (a). (b) cannot go to a file without the factors, and the default (full Newton) has nothing to carry. Measured since (section 9): with `reform_each_time_step` 1 a continued BFGS run repeats the run anyway, and carrying the object between calls of `equilibrate` saves one reformation per call and breaks when anything else factors in between | Steve, MJ |
| RS4 | Solving again after a parameter change (`equilibrate`) | (a) An addition with a row in [beyond_febio.md](beyond_febio.md). (b) Leave it to the caller | (a) | MJ |
| RS5 | A dynamic end state after a parameter change | (a) Static if at rest by a measured tolerance, else the dynamic step goes on (`method="auto"`). (b) Always dynamic. (c) Always static | (a), with the measure returned so the caller sees which was taken and why | MJ |
| RS6 | The file | (a) This package's own `.npz`. (b) FEBio's dump. (c) VTKHDF with the restart data as field data | (a) now. (b) needs FEBio's stream layout, which is not documented, and would be for exchanging a restart with FEBio; worth a question to Steve only if someone wants that | MJ, Steve |
| RS7 | What a restart may change | (a) FEBio's list, through `system.model`. (b) Also parameter arrays, without `equilibrate` | (a) for `run(start=)`: it solves the next time step with whatever the system holds, so (b) is possible and is the caller's responsibility; the state it starts from is then not an equilibrium of the changed model, and the first time step takes the difference | MJ |
| RS8 | Adding steps at a restart | (a) Not built. (b) Let a State of one system start a run of another with the same field table | (a) until an application asks. Built in v0.4 (section 12) with no mechanism of its own: a State is read onto the model with steps added after its own, the fingerprint permitting | MJ |
| RS9 | A command line option for a restart | (a) None yet. (b) `--dump` and `--restart` on the command line, as FEBio's `-dump` and `-r` | (a) until the file format is agreed (RS6). Built as (b) in v0.4 (Handoff BG, section 12), with the file of RS6 (a) | MJ |

## 8. Verification

- A run stopped at a kept state and continued gives the states of the uninterrupted run: for a static two-step case, a dynamic case, a case with a contact potential, a case with `sticky` (the term with history), and one with trusses and springs; with an automatic time stepper and must points among them. Compared by tolerance, not bitwise, and by the count of states and iterations where the arithmetic is the same.
- The same through a file.
- `equilibrate` after a parameter change against a run from the start with the changed parameter, on a truss network and on a shell with chords, where the equilibrium is unique.
- A case where the two differ (section 6), kept as a test so the caveat stays true.
- `parameter_gradient` at a re-equilibrated state against central differences.
- No FEBio reference: FEBio's restart would be compared by running `febio4 -dump` and `febio4 -r` on a suite input and checking that the continued log equals the uninterrupted one, which tests FEBio and not this code. The comparison this code needs is with its own uninterrupted run, whose agreement with FEBio the other notes hold.

## 9. What was built and measured

November 30, 2026, on a workstation (CPU, and a Quadro RTX 8000 that other work shared, so times are for comparison within a row and not benchmarks).

### Built

| Piece | Where | Decision |
| --- | --- | --- |
| A restart record on every State a run keeps, and two calls on a term for its history; `sticky` gives its attachments | `RestartRecord`, `State.restart`, `Term.restart_data`, `Term.set_restart_data` ([assembly/system.py](../../src/febio_warp/assembly/system.py)), `Sticky` | RS2 |
| `run(system, start=state)` | [analysis/steps.py](../../src/febio_warp/analysis/steps.py) | RS1, RS3 (a new strategy), RS7 |
| `equilibrate`, `rest_measures` | [analysis/restart.py](../../src/febio_warp/analysis/restart.py) | RS4, RS5 |
| `write_state`, `read_state` | [io/state_file.py](../../src/febio_warp/io/state_file.py) | RS6 |
| `equilibrium_gradient`: the static adjoint at a dynamic end state that is at rest (a wrapper, section 5) | [sensitivity/adjoint.py](../../src/febio_warp/sensitivity/adjoint.py) | |

One thing found on the way and corrected: a second `run` of a system with sticky contact started with the attachments the first run ended with. A run from the start now returns terms with history to how they were built (`set_restart_data(None, state)`).

### Measured: a continued run

`tests/test_restart.py`: nine generated cases (two and four static steps, one with a contact potential declared in the second step and one with a rigid body the input moves; a static step followed by a dynamic one; a dynamic step with mass damping; self-contact; sticky contact declared in a step; trusses; springs; a dynamic fold with truss chords, contact and pressure), each continued from several kept states, on the system that made the state and through a file on a system that had not run; also with an automatic time stepper whose step sizes follow the iteration counts, and with must points and states kept at must points only.

| | CPU | GPU |
| --- | --- | --- |
| Largest difference in displacement between a continued run and the uninterrupted one, relative to the largest displacement, over the nine cases | 0 (the same calls in the same order) | 7e-14 |
| Newton iterations of the continued part against the same time steps of the run | The same in every case | The same in the cases measured; the tests allow one |
| Tolerance in the tests | 1e-9 | 1e-9 |

With an automatic time stepper on a device an iteration count can move by one from run to run, and the time steps after it are then other time steps; this holds for two uninterrupted runs as well, so the test follows the path there until a count differs. With `nonlinear="input"` (BFGS) a continued run reforms at its first time step; on `sh_two_step_pressure` its end state is within ten times the input's `dtol` of the run's, which is what the test asks.

Each test was seen to fail with the piece it guards taken out: the term history not put back, the controller's values not restored, the iterations of the last time step not passed to the controller, the reset of term history at a run from the start.

On the open mitral closure (FEBio model repository, project 134; smooth contact tier, full Newton, cuDSS): a run continued from state 184 of 245 took the 61 time steps and 183 iterations the run had taken, and ended 1e-14 mm from it (largest displacement 23 mm). The state file is 1.4 MB.

### Measured: solving again after a parameter change

`tests/test_equilibrate.py`, against a run from the start with the changed parameter:

| Case | Change | `equilibrate` | Run from the start | Difference, of the largest displacement |
| --- | --- | --- | --- | --- |
| `ch_truss_rest_length` (three trusses, static) | Rest lengths +3%; areas +20%; load +10% | 4, 3 and 3 iterations | 30 or 31 | 3e-15 to 3e-14 |
| `vo_fold_with_chords` (folded shell, spring chords, self-contact, static) | Chord rest lengths +2%; contact stiffness +20% | 2 and 4 iterations | 106 | 5e-15 and 2e-14 |
| `bk_mass_damping` (one hex8, dynamic, at rest at its end: `motion` 2e-9) | Pressure +5% | Static: 6 iterations. Dynamic, to `rest_tol` 1e-3: 69 time steps, 185 iterations | 200 time steps, 419 iterations | 2e-9 and 4e-5 |

Tolerances in the tests: 1e-9 for the static cases, 1e-6 and 1e-3 for the two methods on the dynamic one.

### Measured: the open mitral closure

Change: the rest lengths of chord set `A1` (20 springs) +1%. The run is 245 time steps and 814 iterations (134 s alone on the GPU, 180 to 190 s while it was shared).

1. **The closure is not at rest at its end time.** At time 0.02 the forces of the motion are 9e-5 of the internal forces, which looks settled, but the largest nodal speed is 240 mm/s and letting the step go on moves the valve by a further 0.6 to 0.9 mm before it settles (156 more time steps for the motion to fall by a factor of 100). The 1% change in chord length moves the settled valve by 0.24 mm. So on this input the end of the run is farther from the settled state than the effect being studied, and a comparison of two runs at time 0.02 compares two moving states.
2. **The static method fails here.** From the end state, with or without a change, the first Newton step of the static equations moves a node by 3.7 mm, and the step is refused by the contact rule (no node may move farther than `R_out`, 0.5, in one iterate). Without the mass the closed valve is soft in some direction at this state (we have not looked for which: slack chords and free leaflet edges are candidates), and the static solve has no step cutting. Not solved in this thread.
3. **The dynamic method works, from a settled base.** With the base run first brought to rest (156 time steps, 468 iterations, once), and then the change:

| Route to the settled state of the changed valve | Time steps | Newton iterations | Time, shared GPU | Distance from the reference |
| --- | --- | --- | --- | --- |
| Reference: a run from the start, then settled until the motion fell by 1000 | 244 + 164 | 822 + 492 | 182 + 75 s | 0 |
| A run from the start, as it ends at time 0.02 | 244 | 822 | 182 s | 0.61 mm |
| `equilibrate`, dynamic, from the settled base, `rest_tol` 1e-2 | 20 | 64 | 9.5 s | 0.042 mm (rms 0.006) |
| The same, `rest_tol` 1e-3 | 43 | 133 | 17.9 s | 0.014 mm (rms 0.002), 6% of the change |

So, for a settled state of the changed valve: 133 iterations in place of 1,314, a factor of ten, and 18 s in place of 257 s. Part of the 0.014 mm is the base, which was settled a factor of ten less far than the reference. The saving is in the dynamic continuation and not, on this input, in a static solve of a few iterations.

4. **The same equilibrium is reached both ways here.** Started from the old end state with the changed chords, and from the end of a run from the start with them, the two trajectories were 0.39 mm apart at first, 0.074 mm after 80 time steps and 0.003 mm after 160. No path dependence was seen for this change on this input.
5. **The first stop test of the dynamic method was wrong and is corrected.** An absolute level on the forces of the motion (1e-3 of the internal forces) was met after one time step, 98% of the change away from the settled state. The test is now on the unbalanced force relative to its value at the start.

### Measured: the Newton strategy, and whether to carry it (RS3)

On the open mitral closure, on a GPU that other work shared heavily (times compare within the table only). The base run was settled first; then three changes of the rest lengths of chord set `A1` in a row (+1%, +2%, back to +1%), each by `equilibrate` with the dynamic method to `rest_tol` 1e-3.

| Strategy | Time steps | Newton iterations | Reformations | Time for the three |
| --- | --- | --- | --- | --- |
| Full Newton (`nonlinear="newton"`) | 128 | 388 | 388 | 73 s |
| The input's BFGS (`nonlinear="input"`), `reform_each_time_step` 1 as the input has it | 223 | 678 | 223 | 77 s |
| The same with `reform_each_time_step` 0 | 223 | 686 | 49 | 38 s |

The three end within 3e-4 mm of each other (largest displacement 23 mm).

- **A continued BFGS run repeats the run when the input reforms at every time step**, which is FEBio's default and what the mitral input sets: continued from state 184, the same 70 time steps and 250 iterations, 1e-14 mm from the uninterrupted run. There is nothing to carry in that case: no factor or update outlives a time step.
- **Not reforming at every time step halves the time of a re-equilibration.** The dynamic method takes many small time steps near one state, which is where old factors serve longest: 49 factorizations in place of 223. It is a setting of the input (`reform_each_time_step`), set here on the model the system holds before the solve; whether a run may override such a setting is an open decision of [linear_solve.md](linear_solve.md#strategies-measured-on-a-gpu).
- **Carrying the strategy object from one `equilibrate` to the next was tried and taken out again.** It saves the one reformation a new strategy starts with: at most 3 of the 49 above, and 10 against 12 on `bk_mass_damping`. And it is fragile with cuDSS as it is used here: the factors a strategy holds are replaced by any later factorization of a system of the same size on the device, so an adjoint solve between two calls, which a fit makes, leaves the carried strategy with factors that are gone (the solver refuses them with an error, which is how this was seen). So RS3 stays at (a), now with a measurement behind it: the gain is in how often a strategy reforms, not in keeping it between calls.

### Measured: path dependence

`st_block_released`: a block pulled off a slab it sticks to, with release above `max_traction`. With half the penalty, a run from the start ends held by another node than the first run did; `equilibrate` from the first run's end state keeps that run's attachment. Both are converged (unbalanced force below 1e-10 of the internal forces), and they are 0.30 apart where the largest displacement is 0.34. Kept as a test. On `st_block_on_slab`, without release, the same change gives two states 2e-3 apart, since the nodes attach at other positions on the way.

### Measured: gradients

- `ch_truss_rest_length`: `parameter_gradient` at a state from `equilibrate`, against central differences taken through `equilibrate`: within 1e-6 of the largest entry (the tolerance of the test).
- `bk_mass_damping`, at the settled end of 200 dynamic time steps, the gradient of one displacement with respect to the pressure and the two material parameters: `equilibrium_gradient` agrees with the reverse sweep over the run and with central differences of whole runs to 1e-8 of the largest entry (tolerance 1e-5). `parameter_gradient` at the last state alone, with the tangent of the time step, gives 0.006 of the right value for the pressure. This is the cause of the disagreement reported from the valve with truss chords (section 5). Whether `equilibrium_gradient` then agrees with the sweep on that valve was not run here; by point 2 above, the static stiffness may be poorly conditioned at a closed valve, and by point 1 the state must be settled first.

### Tests run

All passed. Full tier on CPU (730 tests, 46 skipped) with `run(system, start=)` and `equilibrate` in place, and on a Quadro RTX 8000 (731 tests, 44 skipped) with `equilibrium_gradient` too; the run path is shared code. After the last change to the code (the stop test of the dynamic method, which only `equilibrate` uses): the quick tier on CPU (731 tests, 76 skipped) and `tests/test_equilibrate.py` on the GPU; that file again on both after a test of BFGS without a reformation each time step was added. The full tier was not repeated after that change. No FEBio executable was run.

### Added when beams and `normal displacement` came to `main` (December 1, 2026)

Both arrived on `main` while this note was in review, and each has something a state must carry (the two rows added to the table of section 3). The beam gives its history through `restart_data`; `State.rotation_total` and `State.rotation_increment` go to the state file with the other arrays; the offsets of `relative` conditions are a field of the restart record. `tests/test_restart.py` has three more cases: `bm_cantilever_3d` (static beams), `bm_spun_arm` (beams in a dynamic step, 24 time steps) and `bk_normal_displacement_tube` (a `relative` condition declared in step 2, continued from inside that step). Each agrees with its uninterrupted run to the tolerance of the other cases, on the same system and through a file, and each was seen to fail with the carried history switched off. The three-field solid, the penta6 solid and the tri3 shell keep nothing between converged states.

### Not built, or not checked

- A FEBio restart was not run; section 2 is a reading of the source. Question 22 of [deviations.md](deviations.md#5-questions-these-raise) asks.
- Adding steps at a restart (RS8); a command line option (RS9); FEBio's dump as a format (RS6). (RS8 and RS9 built in v0.4, section 12.)
- The Newton strategy is not carried (RS3), so with `reform_each_time_step` 0 a continued BFGS or Broyden run does not repeat the run's iteration counts. With 1 it does (measured on the closure).
- A static re-equilibration of the closed mitral valve (point 2): a step rule or a ramp of the parameter change for the static method, and a look at which directions are soft.
- A rest test in terms of displacement (how far the state still is from where it will settle) in place of forces.
- Joining a static adjoint at a start state to a sweep over the continuation (section 5).
- `equilibrate` does not retry with a smaller time step when a time step of the dynamic method fails.
- Gradients through `sticky` remain refused (`adjoint_ready`); the restart record now holds the history that refusal names as missing, which is a first step toward lifting it.

## 10. A failed time step and its retry

Added December 17, 2026 (v0.2; Handoff BG, part BG1). The measure: a run that fails or retries a time step gives the same answer as one that did not. FEBio's retry starts from the last converged state (`FEAnalysis::Solve` reads back the shallow dump it wrote before the time step, `FEModel::Implementation::Serialize`), and so does this code's, except where FEBio's dump leaves a value out (below).

### What was built

| Piece | Where |
| --- | --- |
| One place where a failed attempt is undone: `roll_back(system)` calls `rollback` on every acting term, for every `SolveError` that `solve_step` raises (the reformation limit, the step limit of a contact potential, a residual or solution that is not finite, `max_residual`, and what is raised below Newton: a negative Jacobian, the line search), before a retry or the end of the run. Newton no longer rolls back at its `max_refs` raise | `run` in [analysis/steps.py](../../src/febio_warp/analysis/steps.py); `equilibrate` in [analysis/restart.py](../../src/febio_warp/analysis/restart.py) the same |
| The restart record of a State also holds the history of a term that does not act in the State's step but acted before and acts again later | `restart_record`, [analysis/steps.py](../../src/febio_warp/analysis/steps.py) |
| The prestrain constraints keep their corrections at a converged time step (`commit`, which Newton calls after the terms') and return to them in `roll_back` | [constraints/prestrain.py](../../src/febio_warp/constraints/prestrain.py) |
| A failure made on request: `system.fault = Fault(attempt, iteration, kind)` makes that attempt of the run fail, before it touches anything (iteration None) or in the given Newton iteration, at the place and with the error of `max_refs`, `R_out`, a non-finite residual or `max_residual`. For tests only; not an input setting, not FEBio's, read by nothing of the mechanics | `Fault`, `NewtonSettings.fault`, [solvers/nonlinear/newton.py](../../src/febio_warp/solvers/nonlinear/newton.py) |

### The test

`tests/test_retry_path.py`. For one input per term with history (a viscoelastic solid, the three-field solid with augmentation, a truss with a law with history, the strain-invariant beam with fibers, the fiber beam section, the `linear-beam` restored, the rigid system, the rigid lock and the revolute joint with augmentation, the linear constraint set and node distance with augmentation, the slide line, sliding-elastic with augmentation, the sliding pair with friction, sticky with and without augmentation, tied-elastic, the edge-to-surface sliding contact) and per prestrain constraint (`prestrain`, `in-situ stretch`), run A fails an attempt before it touches anything and runs B fail the same attempt after two iterations and in its last, by each kind of error; each then retries and runs to the end. On the CPU A and every B agree to the last bit: the same time steps, iterations, displacements and history of every term at every converged state, but for the rigid lock and the revolute joint (D2, held: their cases hold that A and B differ until it is decided). Quick tier: run B late by a non-finite residual, for all but the four slowest terms; comprehensive tier: every kind, after two iterations and late; the slide line's every kind in the all tier.

### What FEBio's dump leaves out, which this code follows

Here a retry starts from what the failed attempt left, as in FEBio, and A and B differ (`FebioRetry` holds that they do):

- the points of a `linear-beam` part with `beam_retry="febio"`, the default ([deviations.md](deviations.md), 8l);
- the penalties of a rigid lock or a revolute joint that `auto_penalty` raised in the failed attempt (parameters, which a shallow dump leaves out: `FEParamContainer::Serialize`). With the multipliers and the penalties both restored, `rl_lock_auglag` and `bk_rigid_lid_joint` give A equal to B. Whether to depart from FEBio here is a decision for MJ; the tests run those two with `auto_penalty` off;
- the facet of an edge node of the edge-to-surface sliding contact (decision E2 of Handoff AE). On `es_af2_tip_off_flat_plate` with the beam restored A and B agree whether the facet is kept or restored: the facet the failed attempt left is found again there.

### The suspected defects, as found

| # | Suspicion | Found |
| --- | --- | --- |
| D1 | Terms rolled back only on `max_refs` | True. At a retry the terms' own start of an attempt hid it (each returns to its last converged state in `begin_time_step` or at a new time), except at a retry at the same time (`cutback` 1), where sticky contact's run B differed for every kind but `max_refs`. And a run that ended on a failure left the terms as the failed attempt had: the sliding pair's facets (`FailedRun`). Fixed by `roll_back` |
| D2 | The rigid lock has no rollback and no start-of-step restore | True: A and B differ for every kind, `max_refs` too (`bk_rigid_lid_joint` with `auto_penalty` off: the states after the retry are at other times, 0.5373 in place of 0.5333). FEBio's dump holds the multipliers `m_L` and `m_U` (`FERigidLock::Serialize`, `FERigidRevoluteJoint::Serialize`), so FEBio's retry starts from those of the last converged state; this code's note said FEBio kept them. **Held, a tripwire of Handoff BG**: restoring L and U in `begin_time_step` and `rollback` makes A equal B, and changes three stored runs of this code on the `febio_warp` preset, whose smooth contact rejects time steps by `R_out` and retries (`tests/test_rigid_revolute.py`: `OnThePreset`, `MiniClipWithChords`, `ValveSizedClip`; from the first time step, 9 iterations becoming 6). No FEBio comparison changes: the clip cases against FEBio that retry (`mc_clip_c_turned`, `rs_clip_c`) give the same result to the last bit either way. The fix waits for MJ's decision |
| D3 | The sliding pair and the anchored term see a retry only by a change of time | Struck: no failure of its own. `run` retries at the same time only with `cutback` 1 (the controller cuts the step to the end time before an attempt, and a retry shortens it); there the rollback of D1 returns both terms, and with it the same-time retry agrees for every kind on `st_block_on_slab` and `sd_blocks_friction`. Kept as the test `SameTimeRetry` |
| D4 | The record of a State inside step 2 lacks a term acting in steps 1 and 3 | True, but no input can give a term such steps: a term acts in every step or in the one that declares it. With the steps set on the built system (`bk_constraints_in_step`, both constraints in steps 1 and 3), a run continued from inside step 2 was 2.4e-6 off in step 3; now the same to the last bit (`RestartBetweenActiveSteps`) |
| Found in review | The prestrain constraints are not terms (`System.augmentations`) and had no rollback, so a retry went on from the corrections Fc a failed attempt had made | True: `ps_gpa_block` took 13 and 5 iterations after a late fault against 6 and 4 after an early one; `ps_in_situ_constraint_block` 86 and 10 against 14 and 10. FEBio's dump holds them (`FEPrestrainMaterialPoint::Serialize`: F0 and Fc). Fixed: the constraint keeps the corrections and the geometry they were written to when a time step converges (`commit`, called by Newton after the terms), and `roll_back` returns them. The seven inputs with a prestrain constraint are bit-identical to `main` |
| D5 | With `PLOT_MUST_POINTS` the last converged State of a failed run may have no record | Struck in BG1, as no State of a failed run reached the caller then. True once one does: section 11 |

### A run without a failed time step

Unchanged to the last bit on the CPU: every input of `references/small_problems` run to the end on `main` and on this change, iterations and every plotted displacement compared bitwise (the numbers are in the pull request). In such a run `roll_back` is not reached, the fault is None, and the record gains a term only where a term's steps skip a step.

## 11. What a run hands back

Added December 17, 2026 (v0.3; Handoff BG, part BG2). The measure: an interrupted or failed run leaves its plot file and a State to continue from, and nothing downstream reads a traceback or the log's text. What was built is described in [run_path.md](run_path.md), section 3, "What a run hands back" and "A time step at rest"; the test is `tests/test_run_handback.py`.

### The suspected defects, as found

| # | Suspicion | Found |
| --- | --- | --- |
| D5 | With `PLOT_MUST_POINTS` the restart record is made at must points only, so the last converged State of a failed run may have none | True once a failed run hands back its State: on `bk_two_step_contact` with must points, a failure just after the first time step (0.05, not a must point) could hand back no State newer than the one at time 0, the last with a record. Fixed: the record is made at every converged time step; the list `keep_states=True` returns holds the must points, as before (`OnState`) |
| D6 | Every converged State is appended to a list whether or not `keep_states` is set | True: in a run of 25 time steps without `keep_states`, 24 States were alive at the last attempt. Now at most 2 (`NoStateList`) |
| D10 | The command line catches a `SolveError` only | True: an interrupt, a termination signal or another error left no plot file, and none of them a State. Now each leaves the plot file, the log data and `<output stem>.failed.npz` (`CommandLine`, the command line run in a process of its own) |

### Checks

A run failed in its second step, one interrupted by the callback (`KeyboardInterrupt`), one interrupted inside a time step and one stopped by another error of the callback: the State handed back equals the same run's kept State to 1e-12 of the largest displacement, and a run started from it reaches the end and agrees with the run that did not stop (`HandBack`). The counts of each step against the log of a run with a retry (`Counts`). The device memory of `bk_mass_damping` (200 dynamic time steps of one hex8) on a Quadro RTX 8000: without `keep_states` 39 KiB above the start after 10 time steps and at the end; with them 47 KiB and 189 KiB (`NoStateList`, on a GPU).

### A run that does not stop

Unchanged to the last bit on the CPU: every input of `references/small_problems` run on `main` and on this change, iterations and every plotted displacement compared bitwise (the numbers are in the pull request). What such a run does more: the record at every converged time step with `PLOT_MUST_POINTS`, the counts, and a norm taken after an attempt has failed by `max_refs`.

## 12. The state file, and restart from the command line

Added December 17, 2026 (v0.4; Handoff BG, part BG3). The measure: a run killed outright and restarted matches the uninterrupted run; a State of another mesh is refused by name; a model with added steps is accepted.

### What was built

| Piece | Where |
| --- | --- |
| `write_state` writes to a temporary name in the same folder and renames it over the target (`os.replace`), so a write that is killed leaves the file there before, whole. The name is used as given, with `.npz` added only where it has no suffix, and the path written is returned. The plot file and the log data are written the same way (`replace_file`), since a dump rewrites them while the run goes on | [io/state_file.py](../../src/febio_warp/io/state_file.py), [io/atomic.py](../../src/febio_warp/io/atomic.py) |
| File version 2, with `structure`: a sha256 over what a State must fit, and the parts it is taken from: the number and order of the nodes (their ids), the variables at each node (the field table: its variables, its entries, the entry of each variable at each node), the connectivity of every part, the names and kinds of the terms with history with the keys and shapes of their arrays (`Term.history_shapes`), and what each such term's history is indexed by (its layout): the facets of each surface it names, in their order, and its node sets. `read_state` names the first part that differs. Version 1 files are read, with a warning that they carry no fingerprint | `structure`, `read_state` |
| The terms with history, checked on every read (D8): each term of the file is a term of the system of the same kind, with the same keys, both ways (a key the file lacks would leave the term's array as built, a multiplier at zero), and arrays of the shapes the system's term gives (`Term.history_shapes`, which the tied interface gives before it is activated, when it holds no arrays yet); a term of the system with history that the file lacks is an error where a run from the State needs it, that is, where the term acts at or before the State's step and at or after it (the rule of `restart_record`); a term that first acts after the State's step starts afresh there. `Term.has_history` says which terms keep history (the tied interface says so before it is activated) | `_check_terms`; [assembly/system.py](../../src/febio_warp/assembly/system.py) |
| Provenance: the package version and its own commit (that of the checkout whose `src/febio_warp` the package is; none for an installed package, even inside a checkout of another repository), the input's sha256, whether the run that wrote the file had ended in an error (`read_provenance`) | `provenance` |
| `--dump [STRIDE]`: the last converged State to `<output stem>.dump.npz` after every converged time step or every STRIDE of them, and with it the plot file and log data of the states so far. `--restart FILE`: continue from a State to the end; the plot file and log data of the continued run hold the states after it, by default in `<input stem>.restarted.xplt`, and the run says once where the earlier states are (the plot file beside the State file, if there); it refuses to write over that file. Both as keys of a run file (`dump`, `restart`) | [__main__.py](../../src/febio_warp/__main__.py), [runfile.py](../../src/febio_warp/runfile.py); `run(..., results=)` lets the command line write the states so far |
| Added steps: no mechanism of its own. A State of a model is read onto the same model with steps added after its own, since the number of steps is not in the fingerprint; refused, with the reason, where a step brings a variable to a node | `read_state` |

**What the fingerprint leaves out, and so allows to differ:** the controls (the tolerances, `time_steps`, `step_size`, the time stepper), the load curves, the material constants and other parameters, the reference coordinates of the nodes, and the number of steps. The reference coordinates are left out because a change of shape is a parameter change like the others (use (a) of section 4: solve again from the State after a parameter change), and the history is indexed by numbers (of a node, a facet, an integration point), which the connectivity and the layouts fix. A State read onto a model whose controls changed continues its own step as the State recorded it: the end time of the step (`step_end`, FEBio's `m_tend`) and the state of the time stepper are those of the run that wrote it, so a changed `time_steps` or `step_size` of that step takes full effect only from the next step; tolerances apply at once.

**The cost of `--dump` on a long run.** Each dump writes the State (on the open mitral closure, 1.9 MB) and rewrites the plot file of every state so far, so a dump at every time step of a run of n states writes of the order of n²/2 states of plot data; `--dump STRIDE` divides that by the stride, and the State lost to a kill is at most STRIDE time steps old.

### The suspected defects, as found

| # | Suspicion | Found |
| --- | --- | --- |
| D7 | `write_state` writes in place, and `np.savez` adds `.npz` to a name without it | True. A write killed after part of the archive left a file that `np.load` cannot read; `run.state` was written as `run.state.npz`, and nothing was returned. Fixed (`tests/test_state_file.py`, `Write`) |
| D8 | `read_state` checks neither the shapes of a term's history arrays nor a term with history that the file lacks | True. On `st_block_on_slab` a State was read onto the model with one facet less on the sticky surface (fewer anchors), and a State written without the sticky interface was read onto the model with it, both without a word. Fixed (`History`) |
| R1 | (The review of BG3) a State whose sticky surface has its facets in another order is read | True: on `st_block_on_slab`, with the facets of either surface in the reverse order, the anchors pointed at other facets. Fixed by the layouts in the fingerprint (`Layout`) |
| R2 | The shapes of a tied interface are not checked on a system that has not run | True: it gave no arrays before its first update, so `te_blocks` with a facet less read a State of the whole surface. Fixed by `history_shapes` (`Layout`) |
| R3 | The keys of a term's history are checked one way only | True: a file lacking the key `where` of the sticky anchors, or with it renamed, was read. Fixed (`Layout`) |
| R4 | The plot file and log data written at a dump are written in place | True: a write stopped half way left a plot file that does not read and a log file cut short. Fixed (`tests/test_kill_restart.py`, `KilledInTheMiddleOfAWrite`) |
| R5 | The commit in the provenance is that of the enclosing checkout | True for a package installed inside a checkout of another repository. Fixed (`Provenance`) |

### Checks

- **Killed outright and restarted** (`tests/test_kill_restart.py`): `run --dump` in a child process sent SIGKILL after a chosen dump, then `run --restart <stem>.dump.npz`. On `bk_two_step_contact` (static, a contact potential), `bk_mass_damping` with an automatic time stepper (40 dynamic time steps), `st_block_on_slab` (sticky) and `bm_cantilever_3d` (beams): the plot file written at the last dump reads and ends at the dumped time; the continued run has the time steps of the uninterrupted run after the dump, with the same iteration counts on the CPU, and ends at its State to 1e-9 of the largest displacement (read from the restarted run's own last dump, in double precision).
- **The fingerprint** (`Fingerprint`): refused with one element more (a ninth element of the block), with a variable more at a node (a beam element on two of the block's nodes, which gives them a rotation), with a history array of another shape (the facet less; without a fingerprint, by the shapes; on a tied interface of `te_blocks` too, on a system that has not run), with the facets of either sticky surface in the reverse order, and with a history key lacking or renamed; accepted, and continued to the end, with another `dtol`, another load curve, and another Young's modulus. A version 1 file is read with one warning; a version 3 file is refused.
- **Added steps** (`AddedSteps`): `bk_constraints_in_step` written at the end of step 2 of the same input without its third step, continued on the three-step model, against the uninterrupted three-step run: 1e-9 of the largest displacement, the same iterations on the CPU. The same with `st_block_snap_in_step` changed so that its second step brings both the sticky interface and a `relative` prescribed condition (the block moved on from where step 1 left it), written at the end of step 1 of the input without step 2. A beam element on two nodes of the three-step model is refused by the variables at the nodes.
- **The open mitral closure** (project 134, `Dilation_Mitral.feb`, the smooth contact tier, full Newton, cuDSS, a Quadro RTX 8000). The run is 158 time steps and 1,607 iterations (145 s). Run with `--dump 10` and sent SIGKILL after its twelfth dump, at time 0.00699 (time step 120 of 158, 76 %): the dump is 1.9 MB, and the plot file written with it reads, with 121 states. `--restart` took the 38 time steps and 543 iterations of the uninterrupted run, each count the same, said once where the earlier states were, and ended 3.5e-5 mm from the uninterrupted run (largest displacement 16.2 mm, 2e-6 of it). That difference is not the file's, nor the command line's: two runs from the start agree to 9e-15 mm, and a run continued from the same State at time step 120 ends the same 3.5e-5 mm away whether on the system that ran or a fresh one, from memory or from a file, and on `main` before this change. Something of this model with the smooth contact tier is not carried by a restart. It is not the pair list the contact search keeps from one time step to the next (`PairSearch`, kept under `SMOOTH_SKIN` and rebuilt at every restart, since the contact term has no restart data): forgetting both lists (`invalidate`) at time step 120 of an uninterrupted run on `cuda:1` changes its end by 1.2e-14 mm, with the same 1,607 iterations, not by 3.5e-5. The cause, found by the standing tests (section 13, R7): the model's two revolute joints have one name, that of their class, and the restart record, keyed by name, kept the second joint's multipliers for both. Keyed by term, a run continued from time step 120 ends 1e-14 mm from the uninterrupted run, from a fresh system in memory and from a file, as section 9 measured on this input with the settings of then.

### A run with no new option

Unchanged to the last bit on the CPU (the numbers are in the pull request): without `--dump` and `--restart` nothing of a run reads the state file, and `run` changes only by the `results` argument, None by default.

## 13. Standing tests, and the restart sweep

Added December 18, 2026 (v0.5; Handoff BG, part BG4). The measure: a term with history cannot be added without a test of its retry and of its restart, and every input that runs is restarted once, on the CPU and on a GPU, with every failure listed.

### What was built

| Piece | Where |
| --- | --- |
| A restart of one input per term with history and per prestrain constraint (the list of the retry test, `TERMS`): the input run to its end, the State nearest the middle of its converged time steps written to a file, the run continued from it in a new process, and compared. Pass: on the CPU, 1e-9 of the largest displacement and the same counts; where the input's strategy keeps its factors over time steps (`reform_each_time_step` 0, which a restart cannot keep), ten times its `dtol`; on a GPU, its `dtol`, and counts within one until the time steps part. One new process continues every term of a class. Quick tier, but the four slow terms of the retry test (comprehensive) | [tests/test_restart_standing.py](../../tests/test_restart_standing.py), `Restart`, `RestartSlow` |
| The retry test of BG1 (section 10), kept in the quick tier for the same list, with the plain sliding-elastic interface added | [tests/test_retry_path.py](../../tests/test_retry_path.py) |
| The guard: every subclass of `Term` that defines `commit` or `restart_data` is built by an input of `TERMS` (or by a subclass that keeps the same), else it fails and names the class | `Guard` |
| The sweep: the same restart and comparison, each in two new processes, over every input of `references/small_problems` and every suite problem the scoreboard runs (its rows with a result), with at least four converged time steps; the suite's with FEBio's value in every area, as the scoreboard runs them, and the linear solver "cg" where the direct factor is singular (`bt01`), as the scoreboard does. Its tables, on the CPU and on a GPU, are stored beside the scoreboard | [tools/restart_sweep.py](../../tools/restart_sweep.py); `references/febio_suite/restart_sweep_cpu.json`, `restart_sweep_gpu.json` |

### Findings

| # | Found | Status |
| --- | --- | --- |
| F1 | The guard named the plain `sliding-elastic` interface, which keeps the projection of each integration point (its facet and facet coordinates) from one time step to the next and was in neither list. With an input for it (`se_patch_to_target`), the retry test failed on `main`: a retry searched from where the failed attempt left the points (11 time steps, the last in 3 iterations, not 4). And the restart test failed for the augmented form: 1.5e-4 of the largest displacement on `se_al_dome_gaptol`, a continued run searching from no projection. FEBio's dump keeps both (`FESlidingElasticInterface::Serialize`: `m_rs` with each point's data, the target element by `SerializeElementPointers`) | **Fixed** here: the projection is committed, rolled back and in the restart record (`contact/sliding_elastic.py`: 53 lines added and 6 removed, past the limit of fifty by three, and the commit and the rollback as well as the restart calls). A State file written before of a model with either form, plain or augmented, lacks the projection and is refused (section 12) |
| R6 | The prestrain constraints (`prestrain`, `in-situ stretch`) are not terms (`System.augmentations`) and have no restart data: a continued run starts from the corrections of the input, not those of the State. `ps_gpa_block` in four time steps: 13, 5 and 4 iterations after the State, not 4, 4 and 4, and 1.5e-7 of the largest displacement at the end | Open: the record, the restore and the state file's checks take terms only, so the fix is not one term's restart calls. Held in the test as an expected failure |
| R7 | The clip models: 12 of the CPU sweep's failures (`mc_clip_a` to `_d`, `mc_clip_chords`, `mc_clip_valve_b`, `ou_clip_a`, `rs_clip_a` to `_d`, `sa_mc_clip_c`), 4e-7 to 2e-5 of the largest displacement at the end, 1e-2 with an augmented sticky interface, other counts on two, and a negative Jacobian after the restart on `mc_clip_chords`. Each has two or four rigid connectors of one kind, and the terms of a connector take their class's name (`rigid revolute joint`, `rigid lock`); the restart record was keyed by name, so the last connector's multipliers and penalties went to every one of its kind at a restore. Every input with one connector passed, and so did the clips turned to have none. (The read of the cause, from the failing inputs, is Fable's; the investigation here had looked for it in the run loop, having compared each term's arrays at the restore one term at a time, not by key.) | **Fixed** here: every term has a key of its own in the record (`System.restart_keys`: the name, then " #2" and on for a repeat, in the order of the terms, which a build of the same input repeats), for the record, the three restores and the state file; a key taken twice is refused. A two-joint input in the retry and restart tests (`two revolute joints`), whose restart failed before (1.1e-8, counts 13 and not 11). All 12 pass on the CPU. A State file written before of a model with two connectors of one kind is refused, its second key missing |
| R8 | The open mitral closure (section 12): 3.5e-5 mm (2e-6) at the end after a restart at time step 120 of 158; it has two revolute joints | **Closed** by R7's fix: 1.8e-14 mm from a fresh system, 1.1e-14 mm from the State's file, the same counts (`cuda:1`) |
| R9 | On a GPU only, the edge-to-surface sliding contact: after a restart `es_beam_slid_seg_up_3` (in another sweep `_1`) ends 0.034 of the largest displacement away, `es_e5_beam_slid_tol_0p3` takes 13 iterations at time 1, not 8 (in another sweep 18), and `es_e5_beam_slid_tol_0p01` does not converge at time 1. Two runs of the first two from the start agree to 3e-14 and 4e-16; all pass exactly on the CPU | **Not a restart fault** (December 2026). A continued run makes a fresh cuDSS analysis on the matrix at the State, while the uninterrupted run may go on with one made on an earlier matrix of the same pattern; cuDSS's analysis reads the values, so the first solve after the State differs by round-off, with the State, the record, the residual and the tangent equal. The beam inputs are at a branch point, where that round-off picks the other end state; on the e5 inputs it changes the counts of the last time steps. Compared by the GPU rule below, the restarts are exact |
| R10 | On a GPU two runs from the start of `sa_mc_clip_c` differ by 0.010 of the largest displacement, with counts up to 44 apart; the counts of `se_al_two_steps` differ by two between two runs from the start (`se_al_patch_to_quad_target` by one, and in one sweep by two after a restart): the sweep's rule of counts within one is tighter than a GPU run is. And where a count moves, an automatic time stepper steps elsewhere: two runs from the start of the slide line of the restart test (`sl_al_moving_curve` with a time stepper) differ by 1.7e-5 of the largest displacement on a GPU, against its `dtol` of 1e-7, while its restart in one process is exact (4e-15, the same counts); the test skips it on a GPU (`GPU_PARTS`). On an older card (sm_60), `test_retry_path.RetryPath.test_slide_line_augmented` now and then has one state's count two apart between the faulted run and its reference, against an allowance of one: 1 in 61 runs before R11's fix, 5 in 61 after it. The fix makes the retry plan its cuDSS solver afresh, the rounding difference a restart has; the allowance is left as it is until the rule | **Not a restart fault** (December 2026). Without Warp's and cuDSS's deterministic modes a GPU run does not repeat itself, and these inputs are at branch points, where that spread becomes another end state or other counts. With both modes, two runs from the start agree to the last bit, and a restart and a retry agree with their references (the GPU rule below). The retry test's allowance of one on a GPU is left as it is until the test takes the rule |
| R11 | 31 tests of the comprehensive tier fail on a GPU on `main`, in the order the tier runs them: cuDSS returns a non-finite solution (`test_truss_chordae` 4, `test_truss_design_gradients` 9, `test_truss_gradient_table` 18) | **Fixed** (Handoff BH1, December 18): cuDSS's analysis reads the matrix values, and the solver analysed on the singular model of `test_a_junction_that_only_slack_chords_hold_is_named` (every chord slack) stayed in the process-wide cache and returned a non-finite solution for every later matrix of that size and pattern, while a new solver solved the same matrix to round-off. A solver whose factorization or solve fails is now dropped (`cudss.discard`, both cuDSS modules), and so is every cuDSS solver of the system's size when a time step attempt fails in Newton (`solve_step`), since cuDSS can return a finite, wrong solution for a singular matrix (`tests/test_cudss_failure.py`). The three files pass on a GPU (45 tests), and the whole GPU comprehensive tier passes. Moving the solvers to the System is deferred |
| R12 | Forward sensitivities (`run_sensitivity`, sensitivity/forward.py) do not check that the States they are given pass the history from one to the next, as `run_gradient` does since D9 (`_check_history_passes`): across a restart, or from a State read from a file, they go on as from virgin material | **Closed** (December 18, 2026; Handoff BH, part BH3): `run_sensitivity` calls the check of D9, shared with `run_gradient` and naming the sweep, and refuses such States with D9's `NotImplementedError`. Before, a list with a State from a file returned a column of `ve_block_relax` 15 % off, or about 100 % off starting at that State, without a word; a list across a restart in memory raised that a State was left out. Gradients across a restart stay a refusal. A run with no restart is unchanged to the last bit on the CPU (`tests/test_history_adjoint.py`, `ForwardAcrossARestart`; [sensitivity.md](sensitivity.md), section 5, "Through material history") |
| R13 | When a dynamic model that has not run yet is continued from a State, it is updated on the restored State (`analysis/steps.py`, the resume branch: `system.update(state)`, then `system.tangent(state)`) at `newton_iteration` 0, where the uninterrupted run's State had the last iteration of its time step. An edge-to-surface sliding interface with `seg_up` N above 0 then searches the facets (`contact/edge_to_surface_sliding.py`, `update`: a search while the iteration is at most N), where the uninterrupted run, past iteration N, held them. On `es_beam_slid_seg_up_1` run as a dynamic step, the restore moves one node to another facet at the States at t = 0.9 and 0.95. With `seg_up` 0, FEBio's default and that of every dynamic input of `references/small_problems` with this contact (`es_e3`, `es_e4`, `es_e8`, `es_e9` `*_dynamic`), every update searches, and both runs search there | **Not a fault** (December 2026). The first update of every time step is at iteration 0 too (`solvers/nonlinear/newton.py`, `_solve_step`: `state.newton_iteration = 0` before the first `evaluate_residual`) and at the displacement the State left (`analysis/dynamics.py`, `new_dynamic_state`: u copied; the prescribed increment goes to the right-hand side), so it searches exactly when the update at the restore did, whatever `seg_up` is (with N below 0 neither searches). A search does not depend on the facet it starts from (`_project`: a node is kept on its facet if it projects inside it within `search_tol`, else `closest_point.search` runs from the position alone), so both runs leave that update with the same facets. On a tri3 surface that is exact; on a quad4 one, the projection on a facet a node took at the restore starts from the (r, s) of its old facet, and agrees to the round-off of that projection. Between the two updates nothing else reads the facet: `begin_time_step` restores (r, s), the normal and the gap from the record and rebuilds the list of nodes with a facet, which the update rebuilds again; the `tangent` at the restore places the blocks, and its values are not used, since a new strategy reforms after the first update (`Strategy.force_reform`); nothing is written at the restore; the adjoint holds the pairing from the State's record. On a GPU, the facet at the restore can change the pattern of the first matrix and so whether cuDSS reuses an analysis: rounding, which the GPU rule below covers (a fresh analysis at the State). Measured on the CPU: the dynamic `es_beam_slid_seg_up_1` and `_3`, each continued from a file at all 19 of its inner States, end to the last bit with the same counts (38 restarts). Held on the CPU by `tests/test_state_file.py`, `DynamicEdgeContact` (t = 0.9; it fails, 1.5e-2 at the end, when the first update of a time step does not search) |

### The sweeps

At commit `9086f93`, two workers, each process with 2 threads; inputs: 586 of `references/small_problems`, 93 of the suite. Then, at `0e1dede` (R7's fix), the 18 inputs that had failed on either were run again (`--only ... --update`), their rows replaced and marked with that commit; the tables below are the stored ones, after.

| | pass | fail | not runnable, or the run fails | fewer than four time steps, or over 300 s | wall time of the whole sweep |
| --- | --- | --- | --- | --- | --- |
| CPU (Xeon) | 501 | 0 (at `9086f93`: the 12 clip models, R7) | 107 | 71 | 70 min |
| GPU (two Quadro RTX 8000, cuDSS) | 500 | 5: three of the edge-to-surface sliding contact (R9); `se_al_patch_to_quad_target`, `sa_mc_clip_c` (R10) | 107 | 67 | 63 min |

Every suite input the sweep runs passes, on both. On the GPU, two runs of `sa_mc_clip_c` from the start differ by 0.010 of the largest displacement, with counts up to 44 apart, more than its 0.0013 after a restart. Which inputs of the edge-to-surface sliding contact fail on the GPU changes from one sweep to the next (`es_beam_slid_seg_up_1` or `_3`, `es_e5_beam_slid_tol_0p01`, `_0p3`).

Every input that is runnable and has at least four converged time steps was restarted; the others are listed in the tables with the reason (not yet runnable; fewer than four converged time steps; over 300 s).

### The GPU rule for restart and retry tests

Adopted December 2026 (Handoff BH, part BH2). It says how a restart or a retry is compared on a GPU, where a run does not repeat itself unless asked to. It closes R9 and R10 as not restart faults.

**Why a plain comparison fails on a GPU.** Two effects add up.
- **Round-off.** Without Warp's and cuDSS's deterministic modes, sums over elements and the sparse factorization are taken in no fixed order, so two runs from the start differ by round-off.
- **The cuDSS analysis.** cuDSS's analysis reads the values of the matrix it is made on, not only its pattern. A solver is kept per device and size for as long as the pattern stays (`solvers/linear/cudss.py`, `_SOLVERS`). A run continued from a State makes a new analysis on the matrix at the State. The uninterrupted run may instead go on with an analysis made on an earlier matrix of the same pattern. Even with both deterministic modes, the first solve after the State then differs by round-off, while the State, the restart record, the residual and the tangent are equal to the last bit.

**When the round-off matters.** At an input that is at a branch point, that round-off picks one of two end states, or other counts. No tolerance holds such an input. Whether a restart happens to be exact without the rule depends on the State: on whether the uninterrupted run makes a new analysis there itself, because the contact pattern changed.

**The rule.**

1. **Both deterministic modes.** A GPU restart or retry test runs with both deterministic modes on:
   - Warp's: `wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN` with `wp.config.deterministic_max_records = 8`, set before the package compiles (`FEBIO_WARP_TEST_DETERMINISTIC=1`, tests/support.py).
   - cuDSS's: `solvers.linear.cudss.DETERMINISTIC = True`.

   With both on, a run from the start repeats to the last bit, from run to run, from process to process and from card to card. The cost is a slower iteration: for example, 1.3 to 1.5 times on the small contact inputs (December 2026, indicative).
2. **The reference for a restart.** The reference is an uninterrupted run, with both modes, that starts its linear solver anew at the State. For cuDSS today, that means calling `warp_linear.drop_cudss_solvers(system.device, system.n)` at the start of the first attempt from the State's time.
   - Use this reference always, also where the plain run happens to agree.
   - Compare to 1e-12 of the largest displacement, with the same iterations, time steps and retries after the State: the CPU's rule.
   - A term that misses state in its restart record still fails this comparison, whatever the input's branch points.
3. **Several models in one process.** A test that runs more than one model in a process drops the solvers of the system's size at the start of each compared run, so no analysis of the model before is reused. Today the first matrix of a contact model usually has a pattern of its own, so a new analysis is made anyway. That is incidental, not something a test controls.
4. **Retry tests.** A retry test is compared, with both modes, against a reference whose linear solver is started anew at the same attempt. Since R11, every failed attempt drops the solvers of the system's size (`solve_step`). So the retry test's run A, whose fault fails the same attempt before it touches anything, is such a reference as it stands. Compare as in 2.
5. **Without the deterministic modes, or between a GPU and a CPU.** Compare only inputs with one end state. Such inputs are held to 1e-12 of the largest displacement, with counts within three per time step.
   - **How to tell.** An input is at a branch point if moving one node by 1e-10 of the mesh's diagonal, in about ten runs on the CPU, splits its end states or its counts.
   - **Inputs at a branch point.** These take rules 1 and 2, or are compared only up to the time step before the branch. Examples, December 2026, on the settings of the restart sweep: `es_beam_slid_seg_up_*`, `sa_mc_clip_c`, `mc_clip_d` on the FEBIO_WARP preset, `sl_al_moving_curve` with a time stepper, and the last time steps of the `es_e5_*` inputs.
   - **For scale.** In the same examples, the restart's end, with both modes and without the reference of rule 2, differed by 3.4e-2 of the largest displacement on `es_beam_slid_seg_up_1` and by 0.11 on `sa_mc_clip_c`.
6. **Dynamic models with edge-to-surface contact.** They are inside the rule: the search at the restore is repeated by the first update of the next time step (R13, not a fault).
7. **Gradients.** The rule says nothing about gradients across a restart on a GPU; none were compared.

The tests and the sweep do not follow the rule yet. `test_restart_standing.GPU_PARTS`, the sweep's GPU rule ("the input's `dtol`, and counts within one") and the retry test's allowance of one on a GPU are as they were. Moving each to the rule is a change of its own.
