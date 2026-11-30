# Starting a run from a given state (FEBio's restart)

First template for discussion, November 30, 2026 (v0.1). Nothing here is settled.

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

A `State` ([assembly/system.py](../../src/warp_febio/assembly/system.py)) holds the time, the displacement of every entry of the field table, for a dynamic step the velocity, the acceleration and the acceleration the inertial force acts on, the time increment that led to it, and the index of its analysis step. To continue a run exactly, more is needed, by kind of run:

| Case | Carried with the State | Recomputed at the restart |
| --- | --- | --- |
| A static step | `time`, `u`, `step`; the time steps completed in the step (FEBio's `m_ntimesteps`, which numbers the states that follow); the end time of the step | Stresses and all point data (the materials here have no history: the first update of the next time step evaluates them from `u`); the prescribed values and the loads (functions of the time through the load curves) |
| A dynamic step | Also `v`, `a`, `a_mass` and `dt` | The mass (from the parameter arrays); the mass damping factor (a load curve value) |
| The automatic time stepper | The previous step size `dtp`, the retry decrement `ddt`, the index of the next must point and whether the state is at one; the Newton iterations of the last time step, from which the controller chooses the next step size (FEBio: `m_niter`) | The next step size, by the same call a run makes after a converged time step |
| Contact potential, `sliding-elastic` (penalty) | Nothing: neither keeps anything from one converged state to the next | The pairing and the projection, at the first update |
| `sticky` | Which facet each primary node is attached to and where on it. This is history: a node attaches when it comes within `snap_tol` and stays attached | Nothing |
| Full Newton (the default) | Nothing | The tangent and its factors, as in every iteration |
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
3. **Two calls on a term**: `restart_data()` returns what the term must keep with a converged state, or None; `set_restart_data(data, state)` puts it back. Only `sticky` has any today.
4. **`equilibrate(system, state)`** solves for equilibrium at the time of `state` with the system as it now is, starting from `state`. It returns a State with the same restart record, so a run can continue from it.
    - For a state of a static step: Newton from `u`, with the settings of that step.
    - For a state of a dynamic step, two methods. `"static"`: Newton on the static equations (no inertia, no mass damping), which returns a state at rest. `"dynamic"`: the step goes on past its end, in time steps of the size that led to the state, with the loads following their load curves beyond the end of the step (FEBio's default `extend` is `CONSTANT`, which holds them), until the state is at rest or a number of time steps is reached.
    - **At rest** is measured, not assumed: `rest_measures(system, state)` gives the largest velocity and acceleration and the norm of the inertial and damping forces relative to the norm of the internal forces. The last number is how far the state is from static equilibrium, and it decides: `method="auto"` takes `"static"` when it is below `rest_tol` and `"dynamic"` otherwise. A static solve from a state that is not at rest still finds an equilibrium of the changed model; what it then does not stand for is the end state of the full dynamic run, which is not at rest either.
5. **A file of this package's own** for one State with its record: a NumPy `.npz` archive with a format name and version, the arrays, and the record. Not FEBio's dump: that is a stream of FEBio's own objects in the order of their classes, with no published layout, and it holds the model, which here stays in the input file. A later process reads the input, builds the system and reads the State.
6. **What a restart may change.** FEBio's list (section 2), through the model the system holds: the `Control` of a step is read when the step starts or is continued, and a load controller's points when a time is solved. So editing `system.model` between two runs does what a restart input does for `Control` and `LoadData`. One difference: here the end time of a continued step is the one of the record, which is what FEBio keeps too (it does not recompute the end time), so `time_steps` and `step_size` changed at a restart move the step size and not the end of the step. Adding steps needs a new system, since the field table and the activity of the terms are built for the steps of the model; a State of the old system fits the new one when the nodes and their variables are the same. Not built.

## 5. Gradients

- **The static adjoint needs a converged state and nothing of the path to it.** `parameter_gradient(system, state, dJ_du)` linearizes at the state it is given. A state from `equilibrate` is a converged state of the current system, so the gradient at it is the gradient of the output at that equilibrium, however the state was reached. A fit can therefore go: change the parameters, `equilibrate` from the last state, `parameter_gradient`, repeat. What the gradient does not see is section 6: where the equilibrium reached depends on the path, it is the gradient at the equilibrium that was reached.
- **The reverse sweep over a dynamic run** (`run_gradient`, [sensitivity.md](sensitivity.md)) goes back through a list of States, each linearized with the State before it. For a continued run the list is the states up to the start followed by the states of the continuation; the sweep does not know the run was interrupted, provided the parameters were the same in both parts. A sweep over the continuation alone gives the gradient with the start state held fixed, which leaves out the dependence of the start state on the parameters. For a start state that is an equilibrium, that part is one static adjoint solve at the start state with the seed the sweep arrives with; joining the two is not built.
- **After `equilibrate` with the static method of a dynamic end state**, the state is a static equilibrium and the static adjoint applies to it. This replaces the sweep over the closure by one adjoint solve, when the closure ends at rest. With mass damping still acting at the end, the two differ by what the rest measure says.

No new gradient code is proposed: one test that `parameter_gradient` at a re-equilibrated static state matches central differences taken through `equilibrate`.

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
| RS3 | The Newton strategy at a restart | (a) FEBio's by our reading: a new strategy, the first time step reforms. (b) Carry the strategy object in memory, so a continued BFGS run repeats the run's iterations | (a). (b) cannot go to a file without the factors, and the default (full Newton) has nothing to carry | Steve, MJ |
| RS4 | Solving again after a parameter change (`equilibrate`) | (a) An addition with a row in [beyond_febio.md](beyond_febio.md). (b) Leave it to the caller | (a) | MJ |
| RS5 | A dynamic end state after a parameter change | (a) Static if at rest by a measured tolerance, else the dynamic step goes on (`method="auto"`). (b) Always dynamic. (c) Always static | (a), with the measure returned so the caller sees which was taken and why | MJ |
| RS6 | The file | (a) This package's own `.npz`. (b) FEBio's dump. (c) VTKHDF with the restart data as field data | (a) now. (b) needs FEBio's stream layout, which is not documented, and would be for exchanging a restart with FEBio; worth a question to Steve only if someone wants that | MJ, Steve |
| RS7 | What a restart may change | (a) FEBio's list, through `system.model`. (b) Also parameter arrays, without `equilibrate` | (a) for `run(start=)`: it solves the next time step with whatever the system holds, so (b) is possible and is the caller's responsibility; the state it starts from is then not an equilibrium of the changed model, and the first time step takes the difference | MJ |
| RS8 | Adding steps at a restart | (a) Not built. (b) Let a State of one system start a run of another with the same field table | (a) until an application asks | MJ |
| RS9 | A command line option for a restart | (a) None yet. (b) `--dump` and `--restart` on the command line, as FEBio's `-dump` and `-r` | (a) until the file format is agreed (RS6) | MJ |

## 8. Verification

- A run stopped at a kept state and continued gives the states of the uninterrupted run: for a static two-step case, a dynamic case, a case with a contact potential, a case with `sticky` (the term with history), and one with trusses and springs; with an automatic time stepper and must points among them. Compared by tolerance, not bitwise, and by the count of states and iterations where the arithmetic is the same.
- The same through a file.
- `equilibrate` after a parameter change against a run from the start with the changed parameter, on a truss network and on a shell with chords, where the equilibrium is unique.
- A case where the two differ (section 6), kept as a test so the caveat stays true.
- `parameter_gradient` at a re-equilibrated state against central differences.
- No FEBio reference: FEBio's restart would be compared by running `febio4 -dump` and `febio4 -r` on a suite input and checking that the continued log equals the uninterrupted one, which tests FEBio and not this code. The comparison this code needs is with its own uninterrupted run, whose agreement with FEBio the other notes hold.

## 9. What was built and measured

To be filled in with the implementation.
