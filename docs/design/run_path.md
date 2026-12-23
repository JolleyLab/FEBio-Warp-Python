# Run path: from a compiled model to a result

How one run goes from a `Model` to its States: the field table of unknowns, the terms, the system
that sums them, and the Newton loop of one time step. Several steps and `run` are in
[steps.md](steps.md), time integration in [dynamics.md](dynamics.md), the solve and FEBio's
quasi-Newton strategies in [linear_solve.md](linear_solve.md), files in [output.md](output.md),
gradients in [sensitivity.md](sensitivity.md). The form is in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **FEBio decides what goes in and what comes out**; the internals are built for Warp: flat device
  arrays, one kernel set per batch, a fixed matrix pattern, the solution apart from the model.
- **The solver sees a field table and a list of terms** (R2): domains, loads, contact, constraints
  and connectors are all `Term`s.
- **Unknowns are (node, variable) entries**, each a 3-vector; constrained components are masked
  (R1).
- **One Newton loop** follows the input's strategy, FEBio's convergence tests, line search and
  augmentation.
- **Newton and the adjoint ask for different tangents** where FEBio's is not a derivative (R4).
- **Refused:** a model the coverage check rejects (`CoverageError`, before anything is built); a
  negative Jacobian or non-finite stress ends the attempt (section 3).

## 2. The path

```mermaid
flowchart TB
    feb([".feb, or a run file"]) --> model["Model"]
    model --> build["<b>build_system</b><br/>coverage, field table, terms<br/><i>analysis/steps.py</i>"]
    subgraph system["System, on the device"]
        fields["<b>FieldTable</b><br/><i>discretization/fields.py</i>"]
        terms["<b>Terms</b>, one block buffer<br/><i>assembly/system.py</i>"]
    end
    build --> fields & terms
    system --> run["<b>run</b>: steps, time stepper<br/><i>steps.md</i>"]
    run --> newton["<b>solve_step</b><br/><i>solvers/nonlinear/newton.py</i>"]
    newton <--> lin["linear solve<br/><i>linear_solve.md</i>"]
    newton --> state["<b>State</b> per converged time"]
    state --> results(["Results, files<br/><i>output.md</i>"])
    state --> adj["adjoint<br/><i>sensitivity.md</i>"]
```

| Here | FEBio (`e4df3f8`) | Different |
| --- | --- | --- |
| `FieldTable` | `DOFS`, `FESolver::InitEquations` | Entries by (node, variable); constrained components masked, not removed |
| `Term` | `FEElasticDomain`, `FEModelLoad`, `FEContactInterface`, `FENLConstraint` | One contract for all |
| `System` | `FESolidSolver2::Residual`, `StiffnessMatrix` | One block buffer; no application knowledge |
| `solve_step` | `FENewtonSolver::SolveStep`, `FESolidSolver2::Quasin` | Returns a new State |

`build_system(model, device, ...)` checks coverage, builds the field table and every term of every
step (domains by `select_domain`, loads by `select_load`; P1), and takes one argument per area
where this code has a form beside FEBio's (`analysis/choices.py`; `**FEBIO` gives FEBio's in all).

**Run files.** `febio_warp run` also takes a TOML run file (`runfile.py`): input (a path, or a
model repository file with its sha256), preset, choices, device, solver, output, and `[control]`
edits; with `reference`, a FEBio plot file of the input, the run ends with the largest displacement
difference at each time both hold (`compare_plot_files`). It is read into the same `Model`. The device `"auto"` is Warp's preferred one, or the CPU
with a warning where Warp cannot compile for the GPU (`resolve_device`). `tests/test_runfile.py`.

### Per-step control, start, record and gradient guard of a run file

**Decided (R9 to R13), and built.** Every key is optional. A run file without them gives the Model of `apply_control` alone, with
the same `run` arguments, States and counts. A `.feb` given by itself changes only by a flag.

| Key | Meaning | Default | Refused |
| --- | --- | --- | --- |
| `[step.N]`: `dtol`, `etol`, `rtol`, `dtmax`, `dtmin`, `max_retries`, `first_step` | The step whose `id` in the input is N, the number the log and `StepCounts.step` print (R9). `first_step` sets `step_size`, and `time_steps` so that the length stays | The input's | No step of that id once `last_step` has cut (the ids are listed); a time stepper key on a step without one; `dtmax` over a load curve; a `dtmin` above `dtmax` or with `dtforce`; an id two steps have; `first_step` below `dtmin`, not dividing the length, or not the size the time stepper starts with (above `dtmax`; `dtforce`; a must point); a step ended at or before the start; `first_step` in the step the start is inside |
| `restart_sha256` | The sha256 of the `restart` file, checked before the model is built, as `input_sha256` is | Not checked | Another digest; no `restart` |
| `keep = [times]` | The converged State at each time, as `<output stem>_state_t<time>.npz`, from `on_state`. `dump` stays the rolling last State | None | A time at or before the start. After the output is written (exit code 3): a time with no State. A failed run lists the times not reached |
| `--dtol`, `--etol`, `--rtol`, `--dtmax`, `--first-step` | The `[step.N]` key in every step the run solves. A step where it cannot act is passed with a line, as `[control]` passes one | Not given | A key that acts in no step |

**No stepper key (R13).** An adaptive run is the input's own time stepper with `first_step` and
`dtmax` given in the `[step.N]` of each step it should act in. Nothing has a default value: a key
left out is the input's. What such a run was shown to agree with belongs to whoever names the
values, not to the run file.

**Order.** `[control]` (`last_step` first), `[step.N]`, then the flags, each change printed. One
function, `runfile.apply(model, run_file, flags, start=...)`, does this for `run`, the sweep (whose
`--tol` is its flag) and any command over `run`; `start`, the state file, says which steps are
passed, read before the model is built. `tests/test_runfile_steps.py`, which also holds a run file
without these keys to `apply_control` alone.

**With `fixed_grid`** no step has a time stepper: `dtol`, `etol` and `rtol` act, `first_step` sets
the grid, and `dtmax`, `dtmin` and `max_retries` are refused, as `[control]` `dtmax` is. The sweep
removes the time steppers itself, so there these keys of the file are left out with a line
(`tests/test_runfile_steps.py`, `Sweep`).

**The keys a run file has.** The start is `restart` and nothing else; `dump` and `[control]` keep
their meaning. `[control]` is the table of every step, `[step.N]` of one, and the step's value
comes after. A State file already carries `provenance.failed` (`io/state_file.py`): R10.
`restart_sha256` is of the file `restart` names, also where `--restart` names another: the run
says that one is not checked. `keep` writes
each State as it converges (`KeptStates`), so a run that fails later has it; the time stepper is not
made to meet the times. A completed run that has no State at one of them ends with exit code 3, its
output written (`exit_codes.py`). Before a run opens a file, each it writes is held against each it
reads (`check_files` of `febio_command.py`, for both commands). A restart keeps the files of the run
that wrote its start, found by the name of the State file (`run_files.py`): it is refused where its
plot file, log, record, States or axial force file would be one of them, or its VTKHDF file is there already, and a
data file of the input's `<logfile>` gets the plot file's stem before its name. Any other file that
is there and written over by a restart is named. The `febio-warp` command adds to the data files
and to a log that is there already, as FEBio's restart does (`DataRecord::Serialize` opens them to append). `tests/test_runfile_start.py`.

**Gradient guard.** `gradient_refusals(...)` of `run_record.py` returns the reasons; none means
allowed (`tests/test_run_record.py`):

1. The linear solve is not exact: not a direct solver, FP32 factors, a pivoting other than AUTO, a
   gate above 0, or refine `"stagnation"`. `cudss.inexact_reasons` makes the tests of the factors for
   this and for `refuse_gradient_without_pivoting`, so the two cannot differ. A solver added by
   `register` is not known to be direct; `cudss-reuse`, held to the same backward error, counts as one.
2. The time steps depend on the parameters: a retry (`StepCounts.retries`), or a size the time
   stepper took from an iteration count. `TimeStepController.auto` counts those
   (`StepCounts.sizes_from_iterations`): a size equal to `dtmax` or its load curve, to a `dtmin`
   above 0, or set by `dtforce`, a must point or the step's end is the input's, and allowed. This
   holds for the input's own stepper as for one the file set.
3. `dtol`, `etol` or `rtol` as run above the input's, or 0 where the input tests, however it was
   set, in a step the run solved.
4. The run did not complete.
5. The model has a part without a gradient: `run_refusals` (`sensitivity/over_steps.py`) asks each
   step the gradient goes back through for the adjoint solve's own reasons (`step_refusals`), so the
   record and the reverse gradient functions refuse the same.

`run` writes the reasons in the record. `sensitivity/sweep.py` calls the same function: 1, 3
and 5 before its forward run, 2 after it and before the reverse sweep (R11).

**A start is not a reason (R10).** The guard reads the present run only. Every State a file holds is
converged, the one of `.failed.npz` too. The record's `gradients` is one of three:

- "allowed": the gradient of the run as it was. Also from a start its end does not depend on
  (`start_effect`): one static step still to be solved that takes nothing from the state before it,
  with no dynamic step after it, is enough.
- "partial": something of the run's path is held fixed although the end depends on it, named in
  `gradients_held` (`held_fixed`), so this is not the gradient of the run:
  - `start`, where every step still to be solved takes something from the state before it: it is
    dynamic, or has a `relative` condition, a term with anchors or multipliers or that takes the
    state its step starts from, or a beam's rotations. `run_gradient`, for States that begin at a
    saved one, wants `start_fixed=True`.
  - `anchors` of a sticky contact, placed as the run went, and `multipliers` of an augmented one
    (sensitivity.md, section 14).
  - `prestrain corrections`, updated in the run or brought by its start with the update off.
- "refused", with the reasons, material history that spans the start among them
  (`_check_history_passes`).

Gradient over differences of the run, for one weighting of the free displacements: `st_block_on_slab` 0.78 for the Slab's
stiffness and 1.47 for the Block's; `sa_block_on_slab` -0.64 for the Block's, the wrong sign.

A script tests for `== "allowed"`, not for `!= "refused"`. The verdict is for the reverse gradients
(`gradient_method`); forward sensitivities refuse more.

**Record.** `<output stem>.run.json` (`RunRecord`; `tests/test_run_record.py`), written by `run` for
a run file only (R12), three times: before the run, as one that did not complete, which a killed
run leaves in place of an older record; when it ends (exit code 3 where it cannot be written,
`exit_codes.py`), or by `write_partial`; and with the plot
file, named only where this run wrote it. It has the run file, input, start, output, kept and
failed States with their sha256; the device; the settings as written (tables, flags) and as run
(the seven values of each step, `first_step` as the size the time stepper starts with, and
`run_arguments()`); `Results.counts` per step, so cut-backs are counted and not read from log
lines; `completed`, and from the exception of section 3 the failed time, the last converged time
and the error; `gradients`; the seconds of the solve, with the dumps written in it; cuDSS counts; versions (as
`provenance`, with Warp, nvmath-python, cuDSS, CuPy); `settled` ([stop_at_rest.md](stop_at_rest.md)). A caller adds blocks under a name of its
own with `add_block`. The cuDSS counts are sums over the run, without the maxima, which are the
process's. It warns of nothing: what count of cut-backs is too many is the reader's to say.

Records are shared, so none has an absolute path (`shareable`): a file in the record's
folder or below has its path from there, any other its name alone, in options and error texts too.
It tells file names, device (`cuda:0`) and versions, no user or host. What `add_block` adds is as given. Beside
`/dev/null` there is no record.

The kept States and the record with its guard are past FEBio: each takes a row of
[beyond_febio.md](beyond_febio.md) with its test. `[step.N]` is the input edited by hand, and a
test holds a run with it equal to a run of that input.

**Where other work meets this.** A FEBio-style command over `run` calls `runfile.apply`, takes its
retry lines from the counts the record reads, and thins states at the plot writer only, so `keep`
is not thinned. A stop-at-rest choice puts its key in `[control]` and `[step.N]`, not a table of
its own; a step it ends early moves the step's end that a start is tested against and the times
`keep` can reach, and the record and reason 2 of the guard need its verdict.

## 3. One Newton iteration

```mermaid
sequenceDiagram
    participant N as solve_step
    participant S as System
    participant T as Terms
    participant L as Strategy
    N->>S: tangent (at a reformation)
    S->>T: linearize
    N->>L: solve(R)
    L-->>N: increment, masked
    Note over N,T: repeated at each line search trial
    N->>S: update, then residual
    S->>T: update (status), residual
    N->>N: norms, tests; augment if converged
```

`solve_step(system, state0, time, settings, strategy=...)`, as FEBio's `Quasin`:

1. Terms begin the time step. Prescribed targets come from the load curves; their increment enters
   the first right-hand side as `-K du_p` (`System.apply_tangent`) and is then applied.
2. The strategy (`FullNewton`, `ModifiedNewton`, `BFGS`, `Broyden`) solves and decides when to
   reform. With `nonlinear="input"`, the default, it is the input's `qn_method`, so iteration counts
   and automatic step sizes are FEBio's ([linear_solve.md](linear_solve.md), section 6).
3. FEBio's line search, or the full step with `lstol = 0`. Each iterate is evaluated once.
4. Convergence on `dtol`, `etol`, `rtol`, with `min_residual` absolute; with FEBio's strategy also a
   step below `lsmin` and a growing energy norm. At most `max_refs` reformations
   (`FENewtonSolver::ReformStiffness`).
5. Augmentation (section 10), then every term commits.

Not FEBio's, path only: a contact potential's `R_out` limit per iterate, and a rotation cap on
invariant beam nodes ([beams.md](beams.md)).

### A failed time step

Every failure of an attempt is a `SolveError` from `solve_step` (the reformation limit, a step
limit, a non-finite residual, `max_residual`, a negative Jacobian, the line search). Newton undoes
nothing and keeps `state0`; `run` calls `roll_back(system)`, then retries or ends. What is restored,
and the test by `system.fault`, are in [restart.md](restart.md), section 10.

### What a run hands back

`tests/test_run_handback.py` holds each:

- `Results.counts`: a `StepCounts` per step: converged time steps, Newton iterations of every
  attempt including failed ones (as `FEAnalysis::Solve` adds `m_niter`), retries.
- `run(..., on_state=f)` calls `f` with each converged State, time zero included, once its restart
  record is made. Without `keep_states` the run holds the last State only.
- Every exception (a `SolveError`, an interrupt, a callback or device error) reaches the caller
  with `state` (`run(system, start=err.state)` continues), `converged_time`, `failed_time`,
  `counts` and `results`, after a roll back.
- The command line then writes the plot file, log data and `<output stem>.failed.npz`, says so, and
  raises. SIGTERM is an interrupt.

### A time step at rest

When a time step begins at rest, residual and increments are round-off: the relative tests meet
only by chance, and only FEBio's `min_residual` ends it (`tests/test_idle_dynamic_step.py`). The
tests stay FEBio's. When every attempt ended in `max_refs` with a first increment at most 1e-12 of
the displacement, the error says the model was at rest (`at_rest_note`), with the remedies: end the
step when the motion ends, set `min_residual` above the round-off, or ramp a load to the end.
`tests/test_run_handback.py`, `AtRest`.

## 4. Internals built for the device

**Entries.** One node and one variable (`displacement`, `shell displacement`, `rotation`), a
3-vector; 3x3 blocks throughout. `UPDATE_RULE`: displacements add; a beam `rotation` composes within
a time step (`FESolidSolver2::UpdateIncrements`). A rigid body with unknowns adds two entries. Each
component is `FREE`, `FIXED`, `PRESCRIBED` or `DEPENDENT` per step (`StepFields`; [steps.md](steps.md)).

**Masking.** `System.mask` zeros constrained components of a vector; `constrained_matrix` zeros
their rows and columns and adds a unit diagonal, so they solve to zero and symmetry holds. Dependent
entries (rigid nodes, linear constraint parents) are eliminated after assembly
(`assembly/reduction.py`; [rigid_bodies.md](rigid_bodies.md), R1).

**One block buffer, one pattern map.** Each term writes a fixed `block_count` of blocks into its
slice (`bind_blocks`); terms idle in a step hold zeros, so the pattern is the union over steps. It
is analysed once (`bsr_set_from_triplets` with `build_mapping`) and refilled after
(`bsr_set_from_mapped_values`). A term whose pattern follows the solution keeps its own
`contact_matrix`. Mass is one number per block ([dynamics.md](dynamics.md)).

**A domain is a batch**: one element block, one material tree, one kernel per pass with no branch
on type. A kernel cannot throw, so `update` returns a status and `System.update` raises.

**State apart from the model.** Time, `u`, step index, `dt`; dynamic fields; beam totals; history
references; a restart record ([restart.md](restart.md), section 3). Per iterate only the status, a few inner
products and, where a term sets them, the largest move (`R_out`) and rotation (the cap) cross to
the host.

## 5. What is taken from Warp

Warp 1.20.1: `warp.sparse` block matrices and their triplet map; `warp.optim.linear` iterative
solvers; `wp.Tape`; `warp.fem` for `FemSolidDomain`; `wp.HashGrid` for contact search.

**Two solid routes** (R7): `solids="dedicated"`, the default, or `"warp.fem"`, a second
implementation of hex8 and tet4 that checks the first; they agree to round-off
(`tests/test_run_path_fem.py`). The `warp.fem` tet4 sets FEBio's one-point rule explicitly, since
Warp's order-0 tetrahedron rule does not integrate a constant (NVIDIA/warp#2459;
[open_questions.md](open_questions.md)). Shells and penta6 are dedicated only.

## 6. What Newton expects, and where this stands

Newton (the physics library) at `12bf1e6`. Nothing is built against it; nothing here closes it off.

| Newton | Here | Gap |
| --- | --- | --- |
| `solver.step(state_in, state_out, control, contacts, dt)` | `solve_step(system, state, time)` | Absolute time for load curves; a wrapper |
| Forces in `state_in.particle_f` | The nodal load term; lambda is the nodal force sensitivity | The port: forces in, positions out |
| Single precision particles | Double precision entries | Cast at the boundary |
| `CouplingInterface` | Mass exists, not wired | A wrapper |
| `notify_model_changed` | Parameters changed in place | Map the flags |
| Taped steps | `solve_on_tape` | Compatible |

## 7. Gradients

At R(u, p) = 0 with K = -dR/du, dJ/dp = lambda . dR/dp with K^T lambda = dJ/du: one transpose solve
and one reverse pass. Per piece:

- `Term.update`, `residual`: taped by the adjoint, so written for reverse mode; parameters are device
  arrays (`Term.parameters`, `parameter_entries`).
- `Term.linearize`: never taped; `exact=True` gives the derivative (R4).
- `System.update`: `refresh_mass` passes a gradient to a mass that follows parameters.
- `FieldTable`: a prescribed condition's `scale` is a parameter (`prescribed_parameter_gradients`).
- `solve_step`, strategies, augmentation: none; the adjoint factors the exact tangent itself.

`solve_on_tape` puts the solve on a tape and refuses to run inside one; `check_parameter_gradients`
checks every parameter. FEBio's symmetrized pressure stiffness gives a wrong adjoint gradient and
more Newton iterations (`tests/test_run_path_pressure.py`). The reverse sweep: [sensitivity.md](sensitivity.md).

## 8. The examples, and what was checked

`examples/run_path/basic_example.py` and `gradient_check_case.py` (`hex8_pressure.feb`, closed form).

| Test | Compares |
| --- | --- |
| `test_run_path.py` | Four small inputs against FEBio with the direct solves; CG on one (on four in the comprehensive tier), BiCGSTAB and GMRES on two (comprehensive tier); the fixture; K = -dR/du; adjoint |
| `test_run_path_pressure.py` | Closed form, FEBio, stiffness forms, gradients, the tape |
| `test_run_path_fem.py` | `warp.fem` against dedicated and FEBio; tet4 force |
| `test_run_path_checks.py` | Two domains with reactions; FEBio's auto stepper and its failures |
| `test_augmentation_hook.py`, `test_quasi_newton.py` | Section 10; strategies |

These hold two FEBio rules: `AutoTimeStep` receives the converged iteration count, and full Newton
allows `max_refs` iterations. A direct solve is the default since CG needs hundreds of iterations
on shells ([finding](../../findings/2026-11-27_cg-against-cudss.md)).

## 9. Points for review

Checked against FEBio `e4df3f8`; the registry is [overview.md P1](overview.md#p1-how-a-new-term-enters-the-system).

**For Steve and Jeff:** (1) Does masking by (node, variable) lose anything FEBio relies on? Linear
constraints and rigid bodies are dependent entries. (2) Does the order of FEBio's separate passes
ever matter? (3) The residual sign is FEBio's for every term ([deviations.md](deviations.md)).
(4) Approximate tangents beyond those in [sensitivity.md](sensitivity.md), section 4?

**For the Warp team:** (5) Warp has no public way to ask whether a tape records; the code reads its
runtime. Preferred way? (6) A direct solver: cuDSS ([linear_solve.md](linear_solve.md), L1, L2).

## 10. Where the next features attach

A domain is a branch of `select_domain`; a load, of `select_load`; an interface or constraint, a
`Term` appended in `build_system`; a variable, a name with its `UPDATE_RULE`. A term with history
defines `commit`, `rollback`, `restart_data` ([restart.md](restart.md)).

### Augmentation: the hook of a term

FEBio (`FENewtonSolver::DoAugmentations`, `FESolver::Augment`, `e4df3f8`): when the iteration
converges, every active interface, constraint and domain is asked, even after a no; the
reformation count resets; if any declined, the residual is recomputed, the strategy told
(`PreSolveUpdate`), and the stiffness reformed only with `max_ups` 0 or `reform_augment`; counts and
norms carry on. Here (rigid_bodies.md R4):

- `Term.augment(state, naug) -> bool`: True when converged; else it replaces its multipliers.
- Asked: acting terms that define it (`_augments`) and `System.augmentations`. Penalty form answers
  True.
- Multipliers are history: `commit`, `rollback`, `begin_time_step`, `restart_data`.
- `Strategy.after_augmentation` for Broyden. No gradient: a term with multipliers sets
  `adjoint_ready` False.

`tests/test_augmentation_hook.py`.

## 11. Limits

- Refused at build: what the coverage report marks unsupported.
- Read, not followed: `equation_scheme`, `equation_order`, `optimize_bw` (coverage report). The
  solver's `symmetric_stiffness` is followed by the terms whose stiffness is not symmetric: Newton's
  tangent mirrors the lower triangle, as FEBio's symmetric storage does.
- `nonlinear="newton"` is full Newton: same solutions, other counts and step sequences.
- References come from a source build of FEBio ([verification.md](verification.md)).

## 12. Decision points

R1 to R3 are the contract other areas build on; R1, R2, R4 make a gradient one transpose solve.

| ID | Decision | Options | Outcome | Decides |
| --- | --- | --- | --- | --- |
| [P1](overview.md#p1-how-a-new-term-enters-the-system) | How a term enters | (a) Edit the builders. (b) A registry | Open; (a) | Steve, Jeff, Warp team |
| R1 | Numbering | (a) (node, variable), masked. (b) FEBio's equations | (a) | Steve, Jeff |
| R2 | One contract | (a) One `Term` list. (b) Families | (a) | Steve, Jeff |
| R3 | Residual sign | (a) FEBio's. (b) The contact draft's | (a) | Steve |
| R4 | Different tangents | Derivative on request | `linearize(exact=True)` | Steve, Jeff |
| R5 | Unrecorded forward solve | Outside the tape, or a pause | Open; refused inside | Warp team |
| R6 | Shell solver | Preconditioners or a factorization | cuDSS / SciPy LU via `"auto"`; open | Warp team |
| R7 | Two hex8 routes | (a) `warp.fem`. (b) Dedicated | Dedicated default ([elements.md](elements.md), E6); open | Steve, Warp team |
| R8 | The `analysis/static.py` fixture | Correct or leave | Corrected; `RunPath` holds them equal | Steve, MJ |
| R9 | N of `[step.N]` | (a) The step's `id` in the input, as the log prints. (b) Its place, as `last_step` counts | Settled: (a) | MJ |
| R10 | A State marked failed as `restart` | (a) Allowed as now, said in the record. (b) Refused without `restart_from_failed = true`, which changes `--restart` | Settled: (a). Gradients are allowed after any restart; of a dynamic run only with the start explicitly held fixed; across material history refused (section 2) | MJ |
| R11 | The guard in the sweep | (a) Whole: a non-exact forward solve, a looser `--tol` and a step size the stepper chose become refusals there. (b) The record only; the sweep keeps its entry tests, which solve on FP64 factors after any forward run | Settled: (a): one rule, and the linear presets already say "no gradients" | MJ |
| R12 | When the record is written | (a) Every `run` of a run file, never for a `.feb`. (b) Only with `record = true` | Settled: (a): the plot file and log data do not change | MJ |
| R13 | A named stepper | (a) None: `[step.N]` says it, and reason 2 of the guard reads the run. (b) `stepper = "adaptive"` with `[adaptive]` `from_step`, `first_step`, `dtmax`, its own refusals, and a gradient refusal by name | Settled: (a): one way to say it | MJ |
