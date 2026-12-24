# Several analysis steps, with activation by step

Running the steps of a FEBio input in sequence, as FEBio does: each step with its own `Control`, and
what a step declares acting only while it runs; the start of each step, static or dynamic; and the
top-level `Initial` section. FEBio decides what a step means; the internals are arranged for Warp:
one system on the device for the run, a mask and a set of acting terms per step, and a State handed
on. It leans on [run_path.md](run_path.md) (the time step, masking) and [dynamics.md](dynamics.md)
(time integration, mass damping). The form is in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **One system with flags reproduces FEBio's activation** (ST2). Between FEBio's steps the kind of
  each component (open, fixed, prescribed), the acting features, the solver settings and the mass
  change; with constrained components masked, none changes the unknowns or the matrix pattern.
- **Boundary conditions by step are a sequence, not a set**, replayed once on the host in FEBio's
  order (`model/activity.py`).
- **A fixed condition from a later step returns its components to zero** (ST3). **A dynamic step
  after a static one starts from rest** (ST4); **a static step after a dynamic one** runs FEBio's
  predictor (ST6, section 13).
- **Terms enter through `build_system`** (ST1); activity is stamped in one place, so a move to a
  registry stays one migration (section 8).
- **Refused:** section 9.

## 2. A run over steps

```mermaid
flowchart TB
    model(["Model<br/>records of the model and of each step"]) --> table["Activity table<br/>records acting per step;<br/>kind of every component per step"]
    table --> build["build_system, once<br/>every term of every step,<br/>one pattern (the union)"]
    build --> first(["State at time 0"])
    first --> enter
    subgraph step["For each step"]
        direction TB
        enter["System.set_step<br/>mask, acting terms, time integration;<br/>Newton settings, time stepper"] --> hand["enter_step<br/>State handed on;<br/>newly fixed components to zero"]
        hand --> loop["Time steps to the end of the step"]
    end
    loop --> more{"Another step ?"}
    more -- yes --> enter
    more -- no --> out(["Results; States tagged with their step"])
```

## 3. What FEBio does

Our reading of FEBio at `e4df3f8` (4.13.0): `FECore/FEAnalysis.cpp`, `FEModel.cpp`, `FEFixedBC.cpp`,
`FEPrescribedBC.cpp`, `FESolver.cpp`; `FEBioMech/FESolidSolver2.cpp`; `FEBioXML/FEModelBuilder.cpp`,
`FEBioStepSection4.cpp`. Points marked "run" were seen in FEBio 4.13.0 runs of variants of suite
input `ms03` (suite at `986005f`, with a node log of `ux;vx;ax` at node 7): unchanged (MD5 `08cd90999b9f30b452880a2ebe8900ff`), a `zero displacement` on the prescribed face in step 2 (`2aed9032cea8ecb96a5a01f97fb7947a`), and the same at the top level (`1f7cdb2832201d6b7f1fd2797a5e7fb2`). Builds without MKL and with MKL Pardiso agreed to 1e-13; the stored reference `bk_two_step_fix` holds what they showed. Where source and note disagree,
the source is right.

| Item | FEBio | Where |
| --- | --- | --- |
| Top-level features | Activated once at initialization; not touched at a step boundary | `FEModel::Init`, `Activate` |
| A step's features | Held in the model's lists too, switched off as read; activated when the step starts, deactivated when it ends | `FEModelBuilder::AddComponent`, `FEAnalysis::Activate`, `Deactivate` |
| Time | A step starts where the last ended and ends `time_steps` x `step_size` later | `FEAnalysis::Activate` |
| Fixed condition | On: only where the component is open, kind fixed and value zero (run). Off: open, whatever else names it | `FEFixedBC` |
| Prescribed condition | On: prescribed, whatever it was; with `relative` the current value is the offset. Off: open, the value stays | `FEPrescribedNodeSet` |
| The "active" mark | Cleared at each step and set again by the domains; separate bits from the kind, which it leaves alone | `FENode.h` |
| Loads, interfaces, constraints | `IsActive()` asked before each force or stiffness. `sliding-elastic` projects its surfaces when activated; the `contact potential` does nothing then (its neighbor table is built at `FEContactPotential::Init`) | `FESolidSolver2.cpp`, `FESlidingElasticInterface::Activate`, `FEContactPotential::Init` |
| Solver | One per step, with its own settings; equations numbered again from the kinds | `FEAnalysis::InitSolver`, `FESolver::InitEquations` |
| Analysis type | Per step; mass, inertial force and the kinematic update inside `if DYNAMIC` | `FESolidSolver2` |
| Initial accelerations | Only for a dynamic step at time exactly zero; the source asks there "what if the first step is static and the second is dynamic?" | `FESolidSolver2::Init` |
| Time stepper | One per step; must points and end tolerance in the time of the run | `FETimeStepController` |
| State | On nodes, points and interfaces; never reset between steps. The plot file has time zero once | `FEModel::Solve`, `FEBioModel::WritePlot` |

Three consequences. A component fixed at the top level and prescribed in step 1 is open after step
1, though the top-level condition still acts (run); `ms05` has the plain case, a `zero displacement`
of step 1 released in step 2. A static step leaves velocity and acceleration as they were: zero after
rest (run), changed by the predictor otherwise (section 13). And FEBio updates velocity and
acceleration at a constrained component too: at a node a late fixed condition holds, the velocity
alternates and the acceleration grows (run), and through the consistent mass they reach its
neighbors. This is followed; holding with `relative` avoids it.

## 4. Readings that the source corrects, and differences from FEBio

Four plausible readings are wrong at `e4df3f8`. The reset at activation does not release a step's
constraint; the step's deactivation does, by writing "open". Conditions do not combine as a set
(section 3). A late fixed condition does not hold a component where it is; it sets it to zero. And a
dynamic step after a static one has no rule of its own for its start: it takes what the static step
left. FEBio keeps one model for the run, as option (a) of ST2 does, but makes its solver's
equations, vectors and matrix again per step, nearer option (b).

**Differences.** None in the result ([deviations.md](deviations.md), row 21). One in the counts (row 21a): in
the time step where a late fixed condition returns a face to zero FEBio takes one iteration more,
since it moves the nodes at its first update and solves its first iteration without the move; here
the move is a prescribed increment of the first iteration (`tests/test_steps.py`,
`test_overlapping_conditions_and_a_fixed_condition_from_step_2`).

## 5. Design as built

| Piece | How | Where |
| --- | --- | --- |
| Activity table | Host only, once: the steps each record acts in (`records_and_steps`), and per step the kind of each component, replaying section 3. `kind_as_set` gives the set reading for comparison. Conditions read: `zero displacement`, `zero shell displacement`, `zero rotation`, `prescribed displacement`, `prescribed shell displacement`, `prescribed rotation`, `normal displacement`, `prescribed deformation` | `model/activity.py` |
| Coverage per step | Rows for components a late fixed condition returns to zero, for overlaps that follow FEBio's order, for a static step after a dynamic one, and the refusals of section 9 | `model/activity.py` (`coverage_rows`, read by `compiled.py`) |
| Masks | One `StepFields` per step, and one for the first time step where a fixed condition takes components: prescribed to zero, then fixed. `FieldTable.activate` takes `relative` offsets where the step starts | `discretization/fields.py` |
| Terms | `build_system` builds every term of every step and sets `term.steps` after the builder returns. The pattern is that of all terms; one that does not act holds zeros | `analysis/steps.py` |
| `System.set_step` | `free` on the device, the acting `terms` and mass damping loads, the step's time integration or none. The mass is collected once if any step is dynamic | `assembly/system.py` |
| `run` | Per step: its `Control`, Newton settings and a new strategy object, its `TimeStepController` (must points from a `dtmax` curve), plot and output levels, end time from start and `time_steps` x `step_size` | `analysis/steps.py`, `analysis/static.py` |
| Entering a step | `enter_step` hands the State on; a dynamic step after a static one gets zero velocity and acceleration, a rigid body with unknowns its own (`enter_dynamic`). Terms that start acting are activated at that State; `rigid` nodal conditions tie their nodes where they are (`FERigidNodeSet::Activate`) | `analysis/steps.py` |
| Time zero | `initial_state` solves M a = F only when the first step is dynamic; then the initial velocities (section 14) | `analysis/dynamics.py` |
| `sliding-elastic` | Built for a start at time zero; in a later step only against a fixed rigid target, which projects at every update (`se_al_two_steps`) | `compiled.py` |
| `Constraints` in a step | `linear constraint`, `node distance`, `edge-to-surface sliding contact`, `slide-line` | `STEP_CONSTRAINTS`; [constraints.md](constraints.md) |

One step is the special case: one row, every term acting. A displacement applied in one step and
held through the next is a top-level prescribed condition whose curve rises in step 1 and is
constant after; declared inside step 1 it is released in step 2 (`tests/test_two_step_held_map.py`).
A step that adds unknowns of a new kind, or a mesh adaptor, would need more than flags.

## 6. A static step followed by a dynamic one, and gradients

`ms01`, `ms02`, `ms03` and `ms05` are static then dynamic. The dynamic step starts with velocity and acceleration
zero, and `initial_state` runs only at time zero (ST4). Dynamic, static, dynamic: section 13.

**Gradients.** `run_gradient` ([sensitivity.md](sensitivity.md), section 5) sweeps the kept States;
each carries its step, and the sweep calls `System.set_step` before it linearizes. Step boundaries
are times of the input; activation is held as found ([sensitivity.md](sensitivity.md) S3). From a
static step at rest into a dynamic one, the adjoint of velocity and acceleration ends and that of the
displacement passes; a newly fixed component's dependence on earlier steps is cut by the mask.
Refused: a mass damping load acting in a static step after a dynamic one (`run_gradient`), any such
static step (`run_sensitivity`), and a `rigid` nodal condition of a later step.

## 7. Decision points

| ID | Decision | Options | Outcome | Decides |
| --- | --- | --- | --- | --- |
| ST1 | How terms enter the system; the question of [overview.md P1](overview.md#p1-how-a-new-term-enters-the-system) | (a) Edit `build_system` per term. (b) A registry keyed by FEBio's type names | Tabled; (a), with activity set in one place (section 8) | Steve, Jeff, Warp team, MJ |
| ST2 | One system with flags, or one rebuilt per step | (a) One system, union pattern. (b) Rebuild at each boundary | Tabled; (a). Every comparison of section 10 agrees with it | Warp team, MJ |
| ST3 | A fixed condition from a later step | (a) FEBio's: to zero. (b) Hold. (c) Refuse | (a), with a coverage row. Open: is the return to zero intended in FEBio? (question 9; followed meanwhile) | Steve, Jeff, MJ |
| ST4 | A dynamic step not at time zero | (a) FEBio's: as left. (b) Solve M a = F - internal force | (a); (b) only if a valve run needs it | Steve, Jeff, MJ |
| ST5 | Overlapping conditions across levels | (a) Replay FEBio's sequence. (b) A set | (a), with a coverage row where they differ. A top-level prescribed condition under a step's condition is refused: FEBio ends in error ([finding](../../findings/2026-11-29_prescribed-under-released-condition.md)). Open for MJ: does an input rely on it? | Steve, MJ |
| ST6 | A static step with nonzero velocity | (a) FEBio's predictor. (b) Refuse | (a) (section 13) | MJ |

**For ST1.** Steps add one fact per term, stamped after it is built, so they neither need nor block a
registry. FEBio registers classes by type string (`REGISTER_FECORE_CLASS`), one list per module
(`FEBioMech::InitModule`). The branches do not share a signature, which a registry would settle in
the term contract ([run_path.md](run_path.md#12-decision-points), R2).

**For ST2.** No step changes the unknowns; State, history and contact pairs stay with their terms;
the pattern map and the direct solver's analysis are made once. The cost is pattern entries for
terms that act in some steps only.

## 8. What a later move to a registry would touch

If ST1 goes to (b):

| Place | Change |
| --- | --- |
| `select_domain`, `select_load`, and the interface, spring and constraint branches of `build_system` | Become registered builders; `build_system` keeps the order of the families and the loop |
| `LOADS`, `load_support`, `contact_support`, `constraint_support`, `domain_support`, `line_support`, `discrete_support`, `slide_line.inspect_constraint` | The coverage function of a type moves beside its builder |
| The choices that reach one branch (`solids`, `contact`, `springs`, `trusses`, `beams`, `damping_tangent`, `slide_line_tangent`) | Passed to builders through one argument; `analysis/choices.py` is unchanged |
| Mass damping | Not a term; stays in `build_system` or becomes a registered "modifier" |
| The activity table, per-step masks, `term.steps`, `run`, the reverse sweep | Unchanged: `build_system` stamps activity on what a builder returns |
| Tests | Unchanged; they go through `build_system` and `run` |

The next-to-last row is the point: steps are kept out of the builders, so the migration is the same
size with steps as without.

## 9. Reserved

Refused by the coverage report, each with its reason: a `MeshAdaptor` or `Initial` section in a
step; `Rigid` and `Constraints` sections in a step beyond the types [rigid_bodies.md](rigid_bodies.md)
and [constraints.md](constraints.md) name; a `sliding-elastic` interface declared after the first
step unless its target is a fixed rigid body (FEBio's projection at activation between moving
surfaces is not built); a prescribed condition still acting on components a step's end opened
(section 10); `relative` on a `prescribed rotation`. One set of choices serves the whole run.
Restart: [restart.md](restart.md).

## 10. Verification

FEBio test suite at `986005f`, then generated inputs of `references/small_problems` with references
of the pinned FEBio 4.13.0 build. Tolerances and counts live in the tests.

| Input | What it exercises | Test |
| --- | --- | --- |
| Suite `ms01`, `ms02`, `ms03`, `ms05` | A force, a prescribed face or a fixed set released in step 2; FEBio's iterations with `nonlinear="input"` | `test_steps.py`, `test_activity.py`, `test_step_fields.py` |
| `bk_two_step_fix` | ST3, ST4 and ST5 in one hex8 | `test_steps.py` |
| `sh_two_step_pressure`, `bk_two_step_contact` | A release, a force and a contact potential from step 2 | `test_steps.py` |
| One step split in two; gradients across a boundary | Equal to the one-step run; adjoint against differences | `test_steps.py` |
| `sh_two_step_held_map` | A held per-node map | `test_two_step_held_map.py` |
| Loads and `rigid` nodal conditions in a step, suite `ms04` | Acting in their step only, against FEBio | `test_loads_in_step.py`, `test_rigid_nodes_in_step.py` |
| Must points, time stepper, levels per step | Also across a restart | `test_output_levels.py`, `test_restart.py`, `test_run_handback.py` |

Sections 12 to 14 name the rest. The refusal of a prescribed condition under a released one rests on
FEBio runs that end in error ([finding](../../findings/2026-11-29_prescribed-under-released-condition.md);
`test_activity.py`).

## 11. Depends on

Masking (R1) and the `Term` contract (R2) of the [run path](run_path.md#12-decision-points); time
integration and mass damping ([dynamics.md](dynamics.md)); FEBio's quasi-Newton strategies
([linear_solve.md](linear_solve.md), "FEBio's quasi-Newton strategy").

## 12. What was built and measured

Sections 5, 13 and 14 describe what is built. What the comparisons showed:

- **Mass damping in a static step.** FEBio asks every active body load for its stiffness in any
  analysis type, so the damping stiffness enters a static step's tangent though the force is zero.
  `damping_tangent="febio"` (the default) and `"febio-4.13"` do the same; `"exact"` adds nothing,
  with the same state in other counts (`sh_two_step_pressure`). A model with only static steps has
  no mass here, and the coverage report says its counts can differ.
- **A held map.** The back face must be prescribed with the front: FEBio's director is
  D0 + u - su (`FESSIShellDomain.cpp`), so a moved node with zero shell displacement has its director
  sheared. A flat patch drawn in buckles, so the case is a dome.
- **A dynamic time step where nothing moves** (`tests/test_idle_dynamic_step.py`). FEBio's
  convergence test (`FESolidSolver2::Quasin`) is kept: with round-off reference norms, the time step
  converges only by `min_residual`, and an input whose round-off exceeds it fails in both codes. The
  remedy belongs to the input.
- **Not built:** results hold no entry for an interface in a step where it does not act.
  `Dilation_Mitral.feb` (project 134) is held against FEBio develop by `Project134` in
  `tests/test_model_repository.py` (all tier, GPU with cuDSS).

## 13. A static step after a dynamic one

Decision ST6, to FEBio at `e4df3f8`. `FESolidSolver2` tests the analysis type in `Init` (a static
step sets alpha_f and alpha_m to 1 and keeps `beta` and `gamma`), `UpdateKinematics`,
`StiffnessMatrix` and `Residual`, not in `PrepStep`.

| Item | FEBio in the static step | Source |
| --- | --- | --- |
| Velocity, acceleration | The predictor a = (1 - 1/(2 beta)) a_n - v_n / (beta dt), v = v_n + ((1 - gamma) a_n + gamma a) dt, uncorrected; with beta 1/4, gamma 1/2, v = -v_n | `PrepStep` |
| Inertia | None | `Residual`, `StiffnessMatrix` |
| `mass damping` | C times the point velocity. Solid and shell points keep the last dynamic velocity, a constant force; three-field solids and trusses take the nodal velocity, which the predictor changes | `FEMassDamping::force`; the domains' `UpdateElementStress`, `FELinearTrussDomain::Update` |
| Its stiffness | C/dt in 4.13.0, C gamma/(beta dt) since `95263fa` | `FEMassDamping::stiffness` |
| A later dynamic step | Starts from what the static step left | `Init` |

With mass damping in the static step, the static state holds a force from the dynamic velocity. This
is followed; an input that wants the loads alone declares the damping in the dynamic step.

**Built.** `static_predictor` (`analysis/dynamics.py`) writes FEBio's `v` and `a` with the static
step's `beta` and `gamma`; `State.v_material` holds the velocity solid and shell points keep, and is
in the state file. `System._static_damping_residual` applies the damping through the mass blocks, by
`Term.static_velocity_update`, counted in reactions. Velocity and acceleration are written. A beam
node's angular rates take the same predictor; the beam's inertia acts in a dynamic step only, as
FEBio's `InertialForces`. Material history is committed at the end of every time step of either
kind, as in FEBio's `PreSolveUpdate`.

**Tests.** `tests/test_static_after_dynamic.py`, against FEBio 4.13.0: a shell patch, a three-field
hex8, trusses over three steps, a `viscoelastic` block and beams. Two inputs set `max_refs` 2000,
where FEBio's 4.13.0 damping stiffness makes the static iteration converge linearly. A static time
step where nothing changes has a round-off count, so the shell input ends with the ramp
([finding](../../findings/2026-12-02_static-step-converged-before-start.md)).

## 14. Initial conditions: the `Initial` section

Read from FEBio develop at `a2a2bda` and compared with it; `analysis/initial.py`.

| Type | FEBio | What it does |
| --- | --- | --- |
| `velocity` | `FEInitialVelocity` | `FENodalIC::Activate` writes `value` into vx, vy, vz of the node set before the solver starts |
| `shell velocity` | `FEInitialShellVelocity` | The same for svx, svy, svz |
| `prestrain` | `FEInitialPreStrain` | Makes F the prestrain gradient (`init` 1) and, with `reset`, the current positions the reference |

Initial accelerations come from the loads alone: a mass damping load reads point velocities, which
are zero before the first update.

**Built:** `velocity` and `shell velocity` at the top level, with a vector value, written into
`State.v` after the initial accelerations and before the state at time zero; a fixed node takes it
too, as in FEBio. **Refused:** `prestrain` (it moves the reference of the whole mesh, which is built
once here; [prestrain_constraints.md](prestrain_constraints.md)); a map or math value; a static first
step; nodes of a rigid body; an `Initial` section in a step; other initial conditions.

**Tests.** `tests/test_initial_conditions.py`: `bk_initial_velocity`, `bk_initial_velocity_damped`
and `sh_initial_shell_velocity` against FEBio develop, and gradients of a run that starts moving
against differences. The initial velocity itself has no gradient. Suite `dy09` and `ex02` have one
but do not run here (`sliding-facet-on-facet`, the explicit solver).
