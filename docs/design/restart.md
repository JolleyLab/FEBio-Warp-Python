# Starting a run from a given state (FEBio's restart)

Continuing a run from a converged state, as FEBio's restart does; solving again from a converged
state after a parameter was changed, which FEBio does not do; and the retry of a failed time step,
which starts from the last converged state as a restart does. It leans on [steps.md](steps.md) (the
State apart from the model) and [run_path.md](run_path.md) (the run loop). The form and its rules
are in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **FEBio's restart writes the whole model to a file and reads it back. Here the model stays in
  memory** and only the solution is handed over: `run(system, start=state)` continues from a State a
  run kept, one `equilibrate` returned, or one `read_state` read from this package's own file.
- **A State carries what FEBio's dump carries of the solution** (section 3); what FEBio recomputes
  at a restart is recomputed here.
- **`equilibrate`**, an addition, solves again at the time of a state after a parameter change. It
  agrees with a run from the start where the changed model has one equilibrium (section 6).
- **A failed attempt** is undone in one place, `roll_back` (section 10), and **every exit of a run**
  hands back its last converged State (section 11).
- **Refused:** a State without a record, of another mesh, or whose term history does not fit
  (section 12); gradients across a restart where a material has history (section 5); `equilibrate`
  with a material with history. **Not carried:** the prestrain constraints' corrections (R6).

## 2. What FEBio does, by our reading

FEBio's source at `e4df3f8` (4.13.0): `FEBioLib/FEBioRestart.cpp`, `FEBioLib/FEBioModel.cpp`
(`DumpData`, `Serialize`), `FEBioLib/cmdoptions.cpp`, `FEBioXML/FERestartImport.cpp`,
`FECore/FEModel.cpp`, `FECore/FEAnalysis.cpp`, `FECore/FETimeStepController.cpp`,
`FECore/FENode.cpp`, `FECore/FESolver.cpp`, `FECore/FENewtonSolver.cpp`, `FECore/FENewtonStrategy.cpp`,
`FEBioMech/FESolidSolver2.cpp`; and the Restart sections of the User Manual. No FEBio restart was
run. This is our reading of the source, not a statement of the FEBio team.

**Writing.** With `-dump` (`FE_DUMP_MAJOR_ITRS`) `FEBioModel::DumpData` writes after every converged
time step, or every `dump_stride`; `FE_DUMP_STEP` at the end of each step, `FE_DUMP_MUST_POINTS` at
must points. Each write replaces the file. The callback comes after `FEAnalysis::Solve` raises the
count of completed time steps and before the controller chooses the next step size.

**What the dump holds** (`FEModel::Implementation::Serialize`): the time, every node's positions,
velocities, accelerations, reactions and degrees of freedom now and at the previous step, the
materials, every material point (a prestrain point its F0 and Fc, `FEPrestrainMaterialPoint::Serialize`), boundary conditions, loads, contact interfaces (`sliding-elastic` each point's projection: `FESlidingElasticInterface::Serialize`, `m_rs`, `SerializeElementPointers`), constraints, the
current step index and every step, and the load controllers. A step (`FEAnalysis::Serialize`) writes
its controls, start and end time and `m_ntimesteps`; its controller `m_dtp`, `m_ddt`, the retry
count and the next must point; its solver `m_niter` (iterations of the last time step), the
displacement totals and the rigid solver; a quasi-Newton strategy its update count. **Not held:**
the stiffness and its factors, the BFGS or Broyden updates (the solver is made again, setting `m_bforceReform`, so
the first time step reforms), and the points of a `linear-beam`, which have no `Serialize`
([deviations.md](deviations.md), row 8l).

**Reading.** `febio4 -r file` reads a name ending in `.dmp`, or with no extension, as a dump
(`FEBioRestart.cpp`), and any other as a restart input
(root `febio_restart`, whose `Archive` names the dump), which may give:

| Section | What it may change |
| --- | --- |
| `Control` | Of the current step: `time_steps`, `final_time`, `step_size`; the time stepper's `max_retries`, `opt_iter`, `dtmin`; `plot_level`, `plot_stride`; the solver's parameters; any other tag is an error. The step size is set to `step_size`; the end time is not recomputed (commented out in `FERestartControlSection::Parse`) |
| `LoadData` | Load controllers, by id |
| `Step` | New steps, after the existing ones |

**Continuing.** `FEModel::Solve` starts at the current step without activating it again (a dump
solved to its end moves to the next step, one the restart input added);
`FEAnalysis::Solve` solves no initial accelerations (the time is not zero) and asks the controller
for the next step size with the iterations of the last time step, the call the run would have made.
The log is appended to and the plot file continued.
So a restart repeats the run in all the dump holds; with BFGS or Broyden it reforms where the run
would not, so states agree within the convergence tolerances and counts can differ.

**A retry** reads back a shallow dump `FEAnalysis::Solve` wrote before the time step, so it starts
from the last converged state too, but for what that dump leaves out (section 10).

## 3. What a state carries here

A `State` ([assembly/system.py](../../src/febio_warp/assembly/system.py)) holds the time, the
displacement of every entry of the field table, the step index and the `dt` that led to it; in a
dynamic step velocity, acceleration and `a_mass`; with beams the rotation totals and increment;
after a dynamic step the material velocity and acceleration. Its `RestartRecord` (`State.restart`)
adds:

| Field | What | FEBio |
| --- | --- | --- |
| `completed`, `step_end` | Time steps completed in the step, and its end time | `m_ntimesteps`, `m_tend` |
| `iterations` | Newton iterations of the last time step, for the controller | `m_niter` |
| `controller` | `dtp`, `ddt`, `next_must`, `at_must` (`CONTROLLER_STATE`, analysis/steps.py) | `m_dtp`, `m_ddt`, `m_next_must` |
| `offsets` | Where each `relative` condition of the step started | `m_rval` |
| `terms` | Each term's `restart_data()`, by restart key | The term's `Serialize` |
| `equilibrated` | Solved again by `equilibrate`; read by the gradients | None |

Recomputed at a restart, as in FEBio: point data and stresses, the contact pairing of terms without
history, the tangent and its factors, quasi-Newton updates.

**Terms with history** (18 kinds): a solid domain whose material has history; the three-field solid
with augmentation; a truss, and the strain-invariant beam, with a law with history; the
`linear-beam` (point rotation and curvature, which FEBio's dump has no place for); the fiber beam
section; the rigid system; the rigid lock; the revolute joint; the linear constraint set; node
distance; the slide line; `sliding-elastic`, plain or augmented; the sliding pair, with or without
friction (the projection of each point); `sticky`; `tied-elastic`; `tied-node-on-facet`; the
edge-to-surface sliding contact.

**Restart keys.** `System.restart_keys()` keys a record by the term's name, with " #2", " #3" and on
for a repeat, in the order a build of the same input repeats. A key taken twice is refused (R7).

## 4. Design as built

```mermaid
flowchart LR
    run1["run(system, keep_states=True)"] --> states["States with restart records"]
    states --> cont["run(system, start=state)"]
    states --> eq["change a parameter array,<br/>equilibrate(system, state)"]
    eq --> cont
    states --> file["write_state / read_state"]
    file --> cont
```

1. **The record is made at every converged time step**, where FEBio writes its dump
   (`restart_record` in [analysis/steps.py](../../src/febio_warp/analysis/steps.py)). It also keeps
   a term that does not act in the State's step but acted before and acts again later.
2. **`run(system, start=state)`** (`check_start`, then the resume branch of `_run_steps`) sets the
   State's step without activating it again, restores every term's history, the `relative` offsets,
   the `rigid` nodes and the controller, keeps the record's end time, and asks the controller for the
   next step size with the record's `iterations`. A dynamic system that has not run is first updated
   at the State (R13). A run from the start returns every term to how it was built,
   before the initial accelerations are solved for and again after.
3. **On a term**: `restart_data()` gives host arrays by key, or None; `set_restart_data(data, state)`
   puts them back; `has_history()` and `history_shapes()` say what a State read onto it must hold.
4. **`equilibrate(system, state, method="auto")`** ([analysis/restart.py](../../src/febio_warp/analysis/restart.py))
   solves at the time of `state` with the system as it now is, from `state`, and returns a State
   with the same record.
   - `"static"`: Newton on the static equations with the step's settings; a dynamic state comes back
     at rest.
   - `"dynamic"`: the step goes on past its end in time steps of the State's `dt`, loads following
     their curves, until the static imbalance has fallen to `rest_tol` times its value at the start,
     or `max_time_steps`. Relative, since an absolute level stopped after one time step
     ([finding](../../findings/2026-11-30_equilibrate-stop-rule.md)).
   - `"auto"`: static for a static state or a dynamic one at rest (`motion` of `rest_measures`, the
     inertial and damping forces over the internal forces, below `rest_tol`), else dynamic.
   - A state in balance is returned as it is. A failed solve rolls back and raises; no retry.
5. **What a restart may change.** Editing `system.model` between two runs does what FEBio's
   `Control` and `LoadData` do. As in FEBio, `time_steps` does not move a continued step's end; a
   new `step_size` applies at once without a time stepper, while with one the restored controller
   decides. Steps may be added (section 12).

The differences from FEBio are rows 25, 26 and 27 of [deviations.md](deviations.md); `equilibrate`
is row 14u there and A15 of [beyond_febio.md](beyond_febio.md).

## 5. Gradients

- **The static adjoint needs a converged state, not the path.** `parameter_gradient` at a State from
  `equilibrate` is the gradient at the equilibrium reached, so a fit can loop: change, `equilibrate`,
  `parameter_gradient` (`tests/test_equilibrate.py`, `Gradient`).
- **At a dynamic end state at rest**, `equilibrium_gradient`
  ([sensitivity/adjoint.py](../../src/febio_warp/sensitivity/adjoint.py)) linearizes with the static
  stiffness; the time step's tangent, K + alpha_m M / (beta dt^2), is right for the reverse sweep and
  wrong for an equilibrium. Valid where the run is at rest, the static stiffness is not singular, and
  the end state does not depend on the path. `Gradient` holds it against the sweep.
- **A sweep over a continued run without history** goes through the States before and after the
  start as one run, if the parameters were the same. Over `[start, *states]` it holds the start fixed
  and must be asked to, `start_fixed=True`, where the rest depends on the start; the continued run's
  own list, which begins after it (`State.follows`), is refused there
  ([sensitivity.md](sensitivity.md), section 5). Joining a sweep over the continuation alone to a
  static adjoint at the start is not built.
- **Across a restart with history: refused.** A continued run restores history by value, a new array
  the sweep cannot differentiate through, and a State read from a file holds no `State.history`.
  `_check_history_passes` ([sensitivity/over_steps.py](../../src/febio_warp/sensitivity/over_steps.py))
  raises `NotImplementedError`, naming the term and saying to run again from the start with
  `keep_states=True`, for `run_gradient` and `run_sensitivity` (R12; `tests/test_history_adjoint.py`,
  `AcrossARestart`, `ForwardAcrossARestart`).
- Terms whose `adjoint_ready` is False (sticky and the other anchored terms, among others) stay
  refused in any gradient.

## 6. Path dependence

`equilibrate` and a run from the start find the same state where the changed model has one
equilibrium at that load, and can find different converged states where it has several:

- **Sticky contact.** A node that attached stays attached; `equilibrate` keeps the given state's
  attachments, a run from the start may attach others. `tests/test_equilibrate.py`,
  `PathDependence`, keeps such a case.
- **Tension-only members, contact with a gap.** Newton from the old state stays on its branch; a
  run from the start follows the load history.
- **A slack member has no stiffness**, so a static solve can fail where the dynamic run, with mass,
  passes. The run names the cause (`slack_junction_note`).
- **Dynamics.** A dynamic end state is an equilibrium only if the run came to rest.

## 7. Decision points

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| RS1 | The interface of a continued run | `run(system, start=state)` | The same loop from another place, as FEBio's `Solve` | MJ |
| RS2 | Where the record lives | On the State | A State is then enough, in memory or from a file | MJ, Warp team |
| RS3 | The Newton strategy at a restart | A new one; the first time step reforms, as FEBio | With `reform_each_time_step` 1, FEBio's default, nothing outlives a time step; 0 serves `equilibrate`'s dynamic method. Carrying the strategy between calls was rejected ([finding](../../findings/2026-11-30_newton-strategy-at-restart.md)) | Steve, MJ |
| RS4 | Solving again after a parameter change | `equilibrate`, an addition (A15 of [beyond_febio.md](beyond_febio.md)) | A study that changes a parameter need not repeat a long run | MJ |
| RS5 | A dynamic state after a change | `method="auto"`, the measures returned | The caller sees which was taken and why | MJ |
| RS6 | The file | This package's own `.npz` | FEBio's dump follows its classes, holds the model, and has no published layout | MJ, Steve |
| RS7 | What a restart may change | FEBio's list, through `system.model`; a changed parameter array is the caller's | `run(start=)` solves with whatever the system holds | MJ |
| RS8 | Adding steps | No mechanism of its own: the fingerprint leaves out the number of steps | Enough for FEBio's `Step` | MJ |
| RS9 | A command line option | `--dump [STRIDE]`, `--restart FILE`, and run file keys | FEBio's `-dump` and `-r`, with the file of RS6 | MJ |
| D2 | A retry keeps the rigid lock's and revolute joint's multipliers as the failed attempt left them; FEBio's dump restores them (`FERigidLock::Serialize`, `FERigidRevoluteJoint::Serialize`) | **Open.** (a) Keep; (b) restore in `begin_time_step` and `rollback` | (b) makes a retry exact and changes three stored runs on the `febio_warp` preset (`tests/test_rigid_revolute.py`); no FEBio comparison changes. `tests/test_retry_path.py`, `HELD`, holds that they differ | MJ |

## 8. Tests

The reference is this code's own uninterrupted run; FEBio's restart is not compared. Tolerances are
in the tests. `tests/test_restart.py` continues runs of every kind of step, contact and element
from kept States and files; `tests/test_equilibrate.py` holds `equilibrate`, path dependence and the
gradients. The others are named in sections 10 to 13.

## 9. What is built

Everything in sections 3 to 5 and 10 to 13, in the files they name, held by the tests of section 8.
**Not built:** FEBio's dump as a format; the prestrain constraints over a restart (R6); a static
`equilibrate` with step cutting, which a closed valve needs
([finding](../../findings/2026-11-30_equilibrate-mitral-closure.md)); `equilibrate`
with a material with history; a retry inside `equilibrate`; a rest test by displacement; gradients
across a restart with history.

## 10. A failed time step and its retry

A run that fails or retries a time step gives the answer of one that did not. Every failure of an
attempt is a `SolveError` from `solve_step` (the reformation limit, a contact potential's step
limit, a non-finite residual or solution, `max_residual`, a negative Jacobian, the line search);
`run` catches it and calls `roll_back(system)`: every acting term's `rollback`, and the prestrain
constraints (`System.augmentations`), which keep their corrections at a converged time step
(`commit`). Newton undoes nothing. Any other exception inside a time step rolls back too and goes on.

**Where FEBio's dump leaves a value out, this code follows it**, and a retry starts from what the
failed attempt left: the points of a `linear-beam` with `beam_retry="febio"`, the default
([deviations.md](deviations.md), row 8l); the penalties `auto_penalty` raised in a rigid lock or
revolute joint (parameters: `FEParamContainer::Serialize`); the facet of an edge node of
edge-to-surface sliding contact. The rigid lock's and revolute joint's multipliers, which FEBio's
dump restores, are kept too: D2, open.

**The test**, `tests/test_retry_path.py`: `system.fault = Fault(...)`
([solvers/nonlinear/newton.py](../../src/febio_warp/solvers/nonlinear/newton.py); for tests only)
fails a chosen attempt. For each term with history and prestrain constraint (`TERMS`), a run failed
before the attempt touches anything and runs failed later, by each kind, agree on the CPU to the last
bit, but for D2's terms (`HELD`).

**Ids of Handoff BG**, which the code and tests cite; each is fixed and held:

| Id | What | Test |
| --- | --- | --- |
| D1 | Roll back on every failure, not `max_refs` only | `test_retry_path.FailedRun` |
| D2 | Decision, section 7 | `test_retry_path.HELD` |
| D3 | A retry at the same time: no fault of its own | `SameTimeRetry` |
| D4 | History kept over a step where the term does not act | `RestartBetweenActiveSteps` |
| D5 | A record at every converged time step, must points too | `test_run_handback.OnState` |
| D6 | No list of States without `keep_states` | `NoStateList` |
| D7 | `write_state` whole, the name as given | `test_state_file.Write` |
| D8 | History shapes and missing terms checked on reading | `History` |
| D9 | Gradients across a restart refused | `test_history_adjoint.AcrossARestart` |
| D10 | The command line writes on every abnormal exit | `test_run_handback.CommandLine` |
| R1 to R3 | Facet order, tied shapes on a fresh system, history keys both ways | `test_state_file.Layout` |
| R4 | Plot file and log data written whole | `test_kill_restart.KilledInTheMiddleOfAWrite` |
| R5 | The provenance commit is the package's own | `test_state_file.Provenance` |

## 11. What a run hands back

Every exit of `run` that is not a normal end hands back the last converged State with its record
(`err.state`, from which `run(system, start=err.state)` continues), the counts and the Results so
far; the command line writes them, with `<output stem>.failed.npz`. Detail in
[run_path.md](run_path.md), section 3, "What a run hands back"; held by `tests/test_run_handback.py`.

## 12. The state file, and restart from the command line

**Format.** `write_state` writes a NumPy `.npz`, read with `allow_pickle` off: a JSON `meta` (format
`febio-warp state`, version 2; time, `dt`, step; provenance; structure; the record's values and the
keys of its arrays) and arrays (`u`, the State's other arrays it has, `offset{k}`,
`term{k}.{key}`). Versions 1 and 2 are read, 1 with a warning that it has no fingerprint; others are
refused. `.npz` is added only to a name without a suffix; the path written is returned.

**Whole or not at all** ([io/atomic.py](../../src/febio_warp/io/atomic.py)): a temporary file in
the same folder, synced, given the permissions a plain write would, and renamed over the target
(`os.replace`); on any error it is removed and the target left as it was. The plot file and log data
a dump rewrites go the same way (`replace_file`).

**The fingerprint** (`structure`): the node ids in order; the field table; each part's
connectivity; the terms with history by key, with their kinds and array shapes; and what each one's
history is indexed by (its surfaces' facets in order, its node sets). `read_state` names the first
part that differs, then checks the terms both ways (`_check_terms`): a term of the file must be a
term of the system of the same kind with the same keys and shapes, and a term with history the file
lacks is an error where it acts at or around the State's step. Left out, and free to differ:
controls, load curves, material constants and other parameters, reference coordinates (a change of
shape is a parameter change, for `equilibrate`), and the number of steps, so a State continues into
steps added after its own; a step that brings a variable to a node is refused.

**Provenance** (`read_provenance`): the package version and its own checkout's commit, the input's
sha256, and whether the writing run had failed.

**Command line.** `run --dump [STRIDE]` writes the last converged State to `<output stem>.dump.npz`
every STRIDE converged time steps (default 1), with the plot file and log data so far; each dump
rewrites the whole plot file, so dumping each of n time steps writes about n²/2 states. `run
--restart FILE` continues from a dump, a `.failed.npz` or any state file, writing the states after it
to `<input stem>.restarted.xplt` by default, and refuses to write over a file of the run
that wrote the State: its plot file, log, States, axial force files. The input's data files get a
name of their own there, and an existing VTKHDF file is refused ([run_path.md](run_path.md), section 2). A
run file has keys `dump`, `restart`, `restart_sha256` (another file is refused) and `keep`, the
times whose States stay, in `<output stem>_state_t<time>.npz`; a time at or before the start is
refused.

**Tests.** `tests/test_state_file.py`; `tests/test_runfile_start.py`; `tests/test_kill_restart.py` (`run --dump` killed by
SIGKILL, then `run --restart`).

## 13. Standing tests, findings, and the GPU rule

`tests/test_restart_standing.py` restarts one input per term with history and per prestrain
constraint (the retry test's list) from its middle State in a new process; `Guard` fails when a
term class defining `commit` or `restart_data` has no input there. `tools/restart_sweep.py` does the
same over every small input and scoreboard suite input with at least four converged time steps; its
tables (`references/febio_suite/restart_sweep_cpu.json`, `_gpu.json`) are a record, not a gate.

| Id | What | Status | Held by |
| --- | --- | --- | --- |
| F1 | `sliding-elastic` kept each point's projection over time steps without rollback or record; FEBio's dump has it | Fixed; an older State file of it is refused | "sliding-elastic" in `TERMS`; `tests/test_sliding_elastic_auglag.py` |
| R6 | The prestrain constraints have no restart data: a continued run starts from the input's corrections | Open: the record and the file take terms only | `test_restart_standing.KNOWN`, an expected failure |
| R7 | Keyed by name, connectors of one kind (named for their class) all got the last one's multipliers | Fixed by restart keys; an older file of such a model is refused | "two revolute joints" in `TERMS`; `Keys`; `tests/test_name_keys.py` |
| R8 | The mitral closure ended 3.5e-5 mm off after a restart | Closed by R7's fix (two revolute joints) | R7's tests |
| R9 | GPU restarts of some edge-to-surface inputs ended elsewhere | Not a restart fault: the cuDSS analysis (below) | The GPU rule |
| R10 | On a GPU two runs from the start of inputs at a branch point differ by more than the sweep allows | Not a restart fault: a GPU run does not repeat itself without the deterministic modes | `test_restart_standing.GPU_PARTS`; the retry test's GPU allowance |
| R11 | cuDSS analysed on a singular matrix gave non-finite solutions for later regular ones | Fixed: settings pinned, matching off, a failed solver dropped ([linear_solve.md](linear_solve.md)) | `tests/test_cudss_failure.py` |
| R12 | `run_sensitivity` did not check that history passes from State to State | Fixed: refused as in `run_gradient` (section 5) | `test_history_adjoint.ForwardAcrossARestart` |
| R13 | A dynamic system that has not run is updated at the State at iteration 0, so edge-to-surface contact with `seg_up` above 0 searches there | Not a fault: the next time step's first update searches at the same displacement, and a search does not depend on its starting facet | `test_state_file.DynamicEdgeContact` (CPU) |

**The GPU rule for restart and retry tests.** Without the deterministic modes two GPU runs differ by
round-off; and a continued run makes a new cuDSS analysis at the State (solvers are kept per device
and size, `cudss._SOLVERS`) where the uninterrupted run may use an earlier one, so even with the
modes the first solve after the State differs by round-off. At a branch point that picks another end
state or other counts. The rule:

1. Both deterministic modes on: Warp's (`wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN`,
   `deterministic_max_records = 8`, before the package compiles; `FEBIO_WARP_TEST_DETERMINISTIC=1`,
   tests/support.py) and cuDSS's (`solvers.linear.cudss.DETERMINISTIC = True`). They cost about
   1.3 to 1.5 times per iteration on the small contact inputs.
2. The reference for a restart is an uninterrupted run with both modes that drops its cuDSS solvers
   at the State (`warp_linear.drop_cudss_solvers(system.device, system.n)` at the first attempt from
   the State's time), compared as on the CPU: 1e-12 of the largest displacement and the same counts.
3. Several models in one process: drop the solvers at each compared run.
4. A retry test's reference drops the solvers at the attempt that fails.
5. Without the modes, or GPU against CPU, compare only inputs with one end state, to 1e-12 with
   counts within three per time step. An input is at a branch point if moving one node by 1e-10 of
   the mesh's diagonal splits its end states or counts over about ten CPU runs. Such inputs on the
   sweep's settings: `es_beam_slid_seg_up_*`, `sa_mc_clip_c`, `mc_clip_d` on the `febio_warp` preset,
   `sl_al_moving_curve` with a time stepper, the last time steps of `es_e5_*`.
6. Dynamic models with edge-to-surface contact are inside the rule (R13).
7. Gradients across a restart on a GPU: none compared.

The tests and the sweep do not follow the rule yet (`GPU_PARTS`, the sweep's `dtol` and counts
within one, the retry test's allowance of one); moving each is a change of its own.
