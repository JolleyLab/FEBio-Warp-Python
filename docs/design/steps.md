# Several analysis steps, with activation by step

First template for discussion, November 28 and 29, 2026 (v0.2). Nothing here is settled.

**Design and first implementation.** The note was written as a design first and comes with a first implementation, described and measured in [section 12](#12-what-was-built-and-measured): the steps of a model run in sequence, the four two-step problems of the suite take FEBio's time steps and iterations, and three generated two-step inputs agree with FEBio. Sections 1 to 11 are the design as it was written before the code, with the outcome of each decision noted in section 7. Part of the set introduced in [remaining_areas.md](remaining_areas.md); it takes over the "Steps" row of [dynamics.md](dynamics.md#4-proposed), which read "not built" then.

**Scope.** Running the steps of a FEBio input in sequence, as FEBio does: each step with its own `Control`, and with the boundary conditions, loads, interfaces and constraints declared inside it active only while it runs. Every repair in the valve inputs is a sequence of steps, and `Dilation_Mitral.feb` declares an interface inside its step. Out of scope: rigid bodies and their per-step conditions, linear constraints, mesh adaptors, restarts.

**The rule followed.** FEBio decides what a step means. The internals are arranged for Warp: one system on the device for the whole run, a mask and a set of active terms per step, and a State handed from one step to the next.

**What this rests on.** FEBio's source at `e4df3f8`, read for this note: `FECore/FEAnalysis.cpp`, `FECore/FEModel.cpp`, `FECore/FEFixedBC.cpp`, `FECore/FEPrescribedBC.cpp`, `FECore/FESolver.cpp`, `FEBioMech/FESolidSolver2.cpp`, `FEBioXML/FEModelBuilder.cpp`, `FEBioXML/FEBioStepSection4.cpp`, `FEBioLib/FEBioModel.cpp`. Three points were also checked by running FEBio on small variants of suite input `ms03`; they are marked "run" below, and section 10 says which build and which inputs. Everything else is our reading of the source, not a statement from the FEBio team, and where the source and this note disagree the source is right.

## 1. Summary

- **One system with flags can reproduce FEBio's activation, as far as the source shows** (decision ST2). What changes between FEBio's steps is the kind of each nodal component (open, fixed, prescribed), which components are active, the solver settings, and whether mass enters. With unknowns numbered by (node, variable) and constrained components masked, none of these changes the unknowns or the matrix pattern here.
- **FEBio's boundary conditions by step are a sequence, not a union.** Activating and deactivating a condition writes the kind of each component it names, without regard to other conditions on the same component. The mask of a step is therefore found by replaying FEBio's order of activation, in one small host function.
- **A fixed condition that starts in a later step returns its components to zero** (run). It does not hold them where they are. FEBio's way to hold is a prescribed displacement with `relative`, which this code has for `normal displacement` since November 30 and for `prescribed displacement` and `prescribed shell displacement` since December 5, 2026 (`sh_relative_hold_ring_*`; [constraints.md](constraints.md)). A displacement applied in one step is held through the next by a prescribed condition at the top level whose load curve rises in the first step and is constant after; that is built and compared with FEBio (`sh_two_step_held_map`, section 12).
- **A dynamic step after a static one starts from rest** (run): velocity and acceleration zero, and no solve of M a = F. FEBio solves for initial accelerations only when a dynamic step starts at time zero, and its source marks the other case as an open point.
- **The first reading of FEBio's activation holds, with four corrections** (section 4).
- **Terms would keep entering the system as they do now** (decision ST1). Activity by step is set in one place after a term is built, so that a later move to a registry is one migration (section 8).
- **The suite has four two-step problems.** `ms02`, `ms03` and `ms05` need only steps, and FEBio's BFGS for their iteration counts; `ms01` also needs a nodal force that ends with its step, which the same work gives.

## 2. A run over steps

```mermaid
flowchart TB
    model(["Model<br/>records of the model, records of each step"]) --> table["Activity table<br/>which records act in which step;<br/>kind of every component per step,<br/>by replaying FEBio's order"]
    table --> build["build_system, once<br/>every term of every step,<br/>one matrix pattern (the union)"]
    build --> first(["State at time 0"])
    first --> enter
    subgraph step["For each step"]
        direction TB
        enter["Enter the step<br/>mask and prescribed set of the step;<br/>active terms; time integration or none;<br/>Newton settings; time stepper"] --> hand["Hand the State on<br/>u, v, a, history, contact state unchanged;<br/>a newly fixed component set to zero"]
        hand --> loop["Time steps to the end of the step<br/>(run path, unchanged)"]
        loop --> leave["Leave the step<br/>its records stop acting"]
    end
    leave --> more{"Another step ?"}
    more -- yes --> enter
    more -- no --> out(["Results, and the States with the step each belongs to"])
```

## 3. What FEBio does

| Item | FEBio at `e4df3f8` | Where |
| --- | --- | --- |
| What a step may declare | `Control`, `Initial`, `Boundary`, `Loads`, `Constraints`, `Contact`, `Rigid`, `MeshAdaptor` | `FEBioStepSection4::Parse` |
| How a step's feature is held | In the model's list of its family, like a top-level one, and also in the step's own list. It is switched off as it is read | `FEModelBuilder::AddComponent` |
| Top-level features | Activated once, when the model is initialized, in this order: initial conditions, boundary conditions, loads, nonlinear constraints, contact interfaces. They are not touched at a step boundary | `FEModel::Init`, `FEModel::Activate` |
| The loop | For each step: `Activate`, `Solve`, `Deactivate` | `FEModel::Solve` |
| Entering a step | Start time is where the last step ended; end time is start + `time_steps` x `step_size`. The step's features are activated in the order read. Then the "active" mark of every nodal degree of freedom is cleared and the domains set it again, shells last | `FEAnalysis::Activate` |
| The "active" mark | A flag beside the kind of the degree of freedom (open, fixed, prescribed), in other bits of the same byte. Clearing it leaves the kind as it was. It says whether any domain uses the degree of freedom | `FENode::set_inactive`, `set_bc` in `FENode.h` |
| Leaving a step | The step's features are deactivated, and the solver's data (matrix, linear solver) is released | `FEAnalysis::Deactivate` |
| Fixed condition, on | Only where the component is open: kind becomes fixed, and the value is set to zero (run: a node at 0.1 is at 0 after the first time step of the step that fixes it) | `FEFixedBC::Activate` |
| Fixed condition, off | Kind becomes open, whatever else names the component | `FEFixedBC::Deactivate` |
| Prescribed condition, on | Kind becomes prescribed, whatever it was. With `relative`, the current value is kept as the offset | `FEPrescribedNodeSet::Activate` |
| Prescribed condition, off | Kind becomes open, whatever else names the component. The value stays where it is, so the component is released from its last position | `FEPrescribedNodeSet::Deactivate` |
| Loads, interfaces, constraints | The solver asks `IsActive()` of each before it adds a force or a stiffness | `FESolidSolver2.cpp` |
| An interface, on | Some interfaces do work when activated: `sliding-elastic` updates its penalty and projects its surfaces then. The `contact potential` has nothing of its own at activation; its neighbor table is built when the model is initialized | `FESlidingElasticInterface::Activate`, `FEContactPotential::Init` |
| Initial condition in a step | Writes its values to the nodes when the step starts | `FENodalIC::Activate` |
| The solver of a step | Each step has its own solver object, with its own settings and counters. Equations are numbered again when the step starts, from the kinds as they then are, and the total displacement is read back from the nodes | `FEModelBuilder` (`SetFESolver`), `FEAnalysis::InitSolver`, `FESolver::InitEquations`, `FESolidSolver2::Init` |
| Analysis type | Per step. The mass in the stiffness, the inertial force, and the update of velocity and acceleration from the displacement are all inside `if DYNAMIC` | `FESolidSolver2::StiffnessMatrix`, `Residual`, `UpdateKinematics` |
| Initial accelerations | Solved (M a = F) only if the step is dynamic and the current time is exactly zero. The source has a note at that line: "what if the first step is static and the second is dynamic?" | `FESolidSolver2::Init` |
| Time stepper | Each step has its own, starting from its `step_size`. Must points and the end tolerance are in the time of the whole run | `FETimeStepController`, `FEAnalysis::Solve` |
| The state | Kept on the nodes, the material points and the interfaces, and not reset between steps: displacement, velocity, acceleration, history, contact state | No reset in `FEModel::Solve` |
| Plot file | With several steps, the state at time zero is written when the first step is activated. A later step does not write its starting state again | `FEBioModel.cpp`, the plot callback |

Three consequences worth stating on their own.

1. **The kind of a component after several conditions is whatever the last activation or deactivation wrote.** Suppose a component is fixed at the top level and prescribed in step 1. Entering step 1 makes it prescribed. Leaving step 1 makes it open, and nothing fixes it again, although the top-level condition is still listed as active (run: with x of the prescribed face of `ms03` also fixed at the top level, the result is that of `ms03` itself, a face that follows the curve in step 1 and vibrates freely in step 2). The suite problem `ms05` has the plain case: a `zero displacement` declared in step 1 is released in step 2.
2. **A static step leaves velocity and acceleration at zero** (run on `ms03`: both are zero at the last time of step 1 and at the first evaluation of step 2, which then moves under the stored elastic force alone). `PrepStep` applies the predictor of the time integration in every analysis type, but from zero it gives zero. If a static step is given a nonzero velocity, by an initial condition or by an earlier dynamic step, the predictor alone would change it from time step to time step with nothing correcting it. Run and built since December 2, 2026: section 13.
3. **Velocity and acceleration are also updated at constrained components.** In the run that fixes a displaced node in step 2, FEBio reports a velocity that alternates in sign and an acceleration that grows at that node, though it does not move. Through the consistent mass these would enter the inertial force of its neighbors. This looks like a side effect, not an intent, and is one more reason an input would hold a node with `relative` and not with a late fixed condition. It is noted here so that a comparison on such an input is read with care.

## 4. The first reading, and where the source differs

The plan for this work started from a first reading in four points. The source confirms the outline: top-level features act in every step, a step's features act during it, each step has its own `Control`, time continues, and the state carries over. Four things differ or were missing.

| First reading | What the source shows |
| --- | --- |
| "At activation FEBio resets every nodal degree of freedom to inactive ... so a constraint of an earlier step is released unless it is declared again" | The release is real, but that is not its cause. The reset clears a separate mark (does a domain use this degree of freedom) and leaves the kind alone. A step's constraint is released because the step deactivates its own conditions when it ends, and deactivation writes "open" |
| Activation as a set: the conditions of the model plus those of the step | A sequence. Deactivation opens a component even if another, still active, condition names it; activation of a fixed condition applies only where the component is open; a prescribed one overrides (run) |
| Not mentioned | A fixed condition that starts in a later step sets its components to zero (run) |
| "Needs FEBio's rule for the initial velocity and acceleration of the dynamic step" | The rule is: none. They are what the previous step left, which after a static step is zero, and no initial acceleration is solved (run) |

That reading also describes FEBio as keeping one model for the whole run, which is closest to option (a) of decision ST2. That holds for the model and its features. The solver side is closer to option (b): the equation numbers, the vectors and the matrix belong to the step's solver and are made again for each step.

## 5. Proposed

Checked against section 3. Built as option (a) of both tabled decisions (section 7).

| Topic | Proposal | Against FEBio |
| --- | --- | --- |
| The activity table (model side) | One function of the model, with no device code: for every record, the steps in which it acts; for every step, the kind of each component, found by replaying section 3 (top-level conditions in FEBio's order once; then per step, the step's conditions on, and at its end off). The coverage report prints it per step | Same result as FEBio's flags by construction. It is the one place that knows FEBio's order |
| One system | `build_system` builds every term of every step once. The matrix pattern is the union. A term carries the steps in which it acts, set by `build_system` from the table after the term is built; assembly, residual and output skip a term that is not active | FEBio asks `IsActive()` at the same places. A term that is never active with another costs pattern entries that hold zeros |
| Mask and prescribed set per step | `fields.bc` becomes one array per step. Entering a step writes the step's mask to `System.free` (already a device array) and the prescribed mask the Newton step uses | Same unknowns in every step, since a constrained component is masked and not removed (decision R1 of the run path) |
| A newly fixed component | On entering a step, components that become fixed are set to zero in the State handed on, with a row in the coverage report saying so | FEBio's `FEFixedBC::Activate` (run) |
| A released component | Nothing to do: the State keeps its value and the mask frees it | FEBio's deactivation |
| A prescribed condition that starts later | The first time step moves the component from where it is to the curve's value. With `relative` the value at entry is the offset: built for `normal displacement`, `prescribed displacement` and `prescribed shell displacement` (`FieldTable.activate`), still refused for a `prescribed rotation` | `FEPrescribedNodeSet::Activate`, and the first-iteration handling the run path already has |
| `run` | A loop over steps around today's body. Per step: `NewtonSettings.from_record` of its solver, its time stepper, its plot level, start time = the previous end, `tend` = start + `time_steps` x `step_size`, the end tolerance from `tend` | `FEAnalysis::Activate` and `Solve`. The time step controller here already works in the time of the whole run |
| Analysis type per step | The mass coefficients are computed once if any step is dynamic. Entering a step sets the time integration of that step, or none for a static step | The three `if DYNAMIC` places of `FESolidSolver2` |
| Mass damping | Acts in a dynamic step in which its record is active. In a static step it has no force unless a dynamic step went before (section 13); as built, its stiffness enters the tangent there with the damping tangent of FEBio 4.13.0 (`"febio-4.13"`) ([section 12](#12-what-was-built-and-measured)) | FEBio's body force in a static step uses the velocity of the material point, which is zero until a dynamic step has run |
| Interfaces that act on activation | Not built. `sliding-elastic` projects its surfaces when FEBio activates it; here that is done for a start at time zero, and the coverage report refuses the interface when a step after the first declares it. The contact potential needs nothing at activation | `FESlidingElasticInterface::Activate` |
| Results | One list of states for the run, as FEBio's plot file: time zero once, then each step's converged states by its own plot level. Each kept State is tagged with its step | The plot callback |
| One step | The special case: one row in the table, the mask of today, every term active. Results must be unchanged, within the convergence tolerance of the run | |

**Why not rebuild per step.** See decision ST2. In short: the State, the material history and the stored contact pairs would have to be moved between systems; the direct solver's analysis and the pattern map would be redone; and the reverse sweep would walk several systems. FEBio rebuilds its equations because its equations depend on the constraints. Ours do not.

**What option (a) cannot do, as far as we can see.** Nothing in the scope above. Two things outside it would need more than flags and are reasons to look again when they come up: a step that adds unknowns of a new kind (FEBio numbers Lagrange multipliers of active constraints and rigid body equations per step), and a mesh adaptor.

## 6. A static step followed by a dynamic one, and gradients

**Static, then dynamic** (`ms01` to `ms05` are all of this form). The State of a static step has no velocity or acceleration today. On entering a dynamic step the State handed on gets both as zero arrays, and `initial_state`, which solves M a = F, is called only for a dynamic step that starts at time zero, as now. Decision ST4 keeps the alternative on the table.

**Dynamic, then static, then dynamic.** Not in the suite's solid problems as far as we have looked, and FEBio's behavior in it is the unchecked case of section 3, point 2. Proposed: refuse in the coverage report, with the reason.

**Gradients.** The reverse sweep (`sensitivity/over_steps.py`) walks a list of States. With steps it needs, for each State, the mask and the active terms of its step, and the time integration of its step or none. Proposed: each State carries its step index, and the sweep sets the system to that step before it linearizes. Activation is an event held as found in the forward run, as contact pairs are (decision S3 of [sensitivity.md](sensitivity.md#6-decision-points)): the step boundaries are times of the input and do not depend on the parameters. Across a boundary from a static to a dynamic step the adjoint of velocity and acceleration ends, since the dynamic step starts from zeros that depend on nothing; the adjoint of the displacement passes through. Setting a newly fixed component to zero cuts the dependence of that component on the earlier steps, which the sweep gets from the mask.

## 7. Decision points

The first two are tabled by MJ as of November 28, with an interim rule: build (a) in both, keep the evidence here.

| ID | Decision | Options | Interim rule or proposal | For |
| --- | --- | --- | --- | --- |
| ST1 | How terms enter the system, before several steps are built. The same question as [P1 of the work plan](work_plan.md#4-decision-points-of-the-plan-itself) | (a) Edit `build_system` per term, as now. (b) A registry keyed by FEBio's type names, where a term registers its own builder | Tabled; (a) in the meantime, with activity set in one place (section 8) | Steve, Jeff, Warp team, MJ |
| ST2 | One system with active flags, or a system rebuilt per step | (a) One system, union pattern, flags. (b) Rebuild at each step boundary | Tabled; (a) in the meantime. The source reading found nothing in scope that (a) cannot reproduce | Warp team, MJ |
| ST3 | A fixed condition that starts in a later step | (a) FEBio's: the component returns to zero. (b) Hold it where it is. (c) Refuse | Built as (a), and open for MJ: (a), with a row in the coverage report naming the components that move. For Steve and Jeff: is the return to zero intended, or would FEBio prefer to hold | Steve, Jeff |
| ST4 | The start of a dynamic step that is not at time zero | (a) FEBio's: velocity and acceleration as left, zero after a static step. (b) Solve M a = F - internal force at the step's start, a consistent start | Built as (a), and open for MJ. (b) could become a named choice later if a valve run shows a need; FEBio's own source leaves the point open | Steve, Jeff |
| ST5 | Overlapping conditions on one component across levels (section 3, point 1) | (a) Replay FEBio's sequence, so a top-level fixed component can end up open. (b) Treat conditions as a set | Built as (a), and open for MJ: (a), and a row in the coverage report wherever the replay and the set differ, so that an input that depends on it is seen. A FEBio run confirms the sequence (section 10). The overlap the other way round, a top-level prescribed condition under a condition of a step, is refused: FEBio ends in error on it (section 10). For Steve: is an input expected to rely on this | Steve |
| ST6 | A static step that starts with nonzero velocity | (a) Reproduce FEBio's predictor. (b) Refuse until needed | Built as (a) since December 2, 2026 (section 13), on the word of Handoff K; (b) before. An initial velocity condition is read since December 6, 2026 (section 14), in a model whose first step is dynamic; with a static first step it is refused | MJ |

### Evidence on ST1

| | For (a), edit per term | For (b), a registry |
| --- | --- | --- |
| Steps | Steps add one fact per term (when it acts). If `build_system` sets it after the term is built, no branch learns about steps, so steps add nothing to the cost of (a) | The same fact would be set in the same place. Steps neither need nor block a registry |
| FEBio | | FEBio creates every class from its type string through one kernel (`REGISTER_FECORE_CLASS`, `FECoreKernel::Create`). Its registrations are one list per module (`FEBioMech::InitModule`), which is nearer to "one table in one file" than to "each term registers itself" |
| This code today | Four load types, three kinds of interface or constraint, five kinds of part. The branches are short, and the order of terms in the list is visible in one function; FEBio's solver takes domains, loads, contact and constraints in a fixed order too | Three pieces of work edited `build_system` and `select_load` on November 28 and had to be ordered to avoid conflicts. `LOADS`, a table by type name, already exists for the coverage report, so half of a registry is there for loads |
| What a builder needs | | The branches do not have one signature: a domain needs the block and the directors, a load its record, the potential a tier, the slide line a tangent choice, mass damping is not a term. A registry has to settle that signature, which is a design question for the term contract (R2), not for steps |
| Cost of waiting | Each new term adds one more branch to move later | |

### Evidence on ST2

| | For (a), one system with flags | For (b), rebuild per step |
| --- | --- | --- |
| FEBio | One model for the run; features switched by `IsActive()` | Equations, vectors and matrix are made again per step, and the solver is a new object |
| Unknowns | Numbering by (node, variable) with masking means no step changes the unknowns, so there is nothing to rebuild for | Would be the natural form if unknowns were removed when constrained (option (b) of R1), or once a step can add unknowns |
| State | One State layout for the run; history and stored contact pairs stay with their terms | Each of these has to be carried to the new system |
| Linear solve | The pattern map and the direct solver's analysis are made once | A pattern per step is smaller where steps differ much, for example an interface that acts in one step only |
| Gradients | The sweep sets a step on one system | The sweep holds a system per step |
| Cost | Inactive terms occupy pattern entries and memory for the whole run | Build time per step: kernels are cached, so mostly the pattern and the mass |
| Risk | A place that forgets to ask whether a term is active. Kept small by asking in the system's loops over terms and not in the terms | Two code paths for one step and several |

Nothing read or run for this note shows (a) failing to reproduce FEBio's activation, so the stop-and-report condition of the interim rule is not met. Building it (section 12) did not change that: every FEBio comparison made agrees with one system and flags.

## 8. What a later move to a registry would touch

If ST1 goes to (b) after steps are built, as the code is planned here:

| Place | Change |
| --- | --- |
| `select_domain`, `select_load`, and the interface, spring and constraint branches of `build_system` | Become registered builders; `build_system` keeps the order of the families and the loop |
| `LOADS`, `load_support`, `contact_support`, `domain_support`, `line_support`, `discrete_support`, `slide_line.inspect_constraint` | The coverage function of a type moves beside its builder |
| The choices that reach one branch (`solids`, `contact`, `springs`, `damping_tangent`, `slide_line_tangent`) | Passed to builders through one argument. `analysis/choices.py` itself is unchanged |
| Mass damping | Still not a term; its special case stays in `build_system` or becomes a registered "modifier" |
| The activity table, the per-step masks, `term.steps`, `run`, the reverse sweep | Unchanged. Builders are not told about steps: `build_system` stamps activity on what a builder returns |
| Tests | Unchanged, since they go through `build_system` and `run` |

That last-but-one row is the point of the interim rule: steps are kept out of the builders so that the migration is the same size after steps as before.

## 9. Reserved

- `Rigid` and `MeshAdaptor` sections in a step, and linear constraints: refused in the coverage report.
- An `Initial` section in a step: refused (neither application input has one). The top-level section is read since December 6, 2026 for `velocity` and `shell velocity` (section 14).
- Built since (section 13): a static step after a dynamic one (ST6).
- Different `solids`, `contact` or other choices per step: one set of choices for the run.
- Restart: since built, in [restart.md](restart.md).

## 10. Verification

FEBio test suite first (commit `986005f`), then small inputs for what it lacks. Each on CPU and on a GPU. All of these now exist and pass; the numbers are in section 12. The generated inputs are `sh_two_step_pressure`, `bk_two_step_fix`, `bk_two_step_contact` and, since November 29, `sh_two_step_held_map` of `references/small_problems`. References for the added inputs are made with the pinned FEBio 4.13.0 build, as `references/small_problems/make_references.py` does.

| Input | Source | What it exercises | Compared |
| --- | --- | --- | --- |
| `ms03` | Suite | One hex8. Step 1 static with a prescribed displacement declared in the step; step 2 dynamic, the displacement released: free vibration from rest | Steps, iterations, solution norm against the suite's stored values. The inputs set BFGS (`max_ups` 10): with FEBio's strategy (`nonlinear="input"`) steps, iterations and norm; with full Newton, steps and norm |
| `ms02` | Suite | The same on a mesh of hex8 | Same |
| `ms05` | Suite | A `zero displacement` declared in step 1 and released in step 2; a top-level prescribed displacement through both; time steppers in both steps | Same |
| `ms01` | Suite | A nodal force declared in step 1 that ends with it | Same |
| `sh_two_step_pressure` | Added | Lee-Sacks shell patch: pressure ramp in step 1 (static), a second load declared in step 2 (dynamic) and an edge released | Displacement and stress against FEBio |
| `bk_two_step_fix` | Added | One hex8: a `zero displacement` that starts in step 2 on a displaced face (ST3), and a component fixed at the top level and prescribed in step 1 (ST5) | Displacement against FEBio, as stored references of what the runs below showed |
| `bk_two_step_contact` | Added | A contact potential declared in step 2 | Displacement, and that step 1 equals the run without the interface |
| `sh_two_step_held_map` | Added November 29 | A domed Lee-Sacks shell patch in two dynamic steps: part of the boundary moved by a per-node map (front and back face) in step 1 and held through step 2, which declares the pressure. The pattern of the published band annuloplasty ([valve_workflow.md](valve_workflow.md), section 4.2) | Displacement of every node and stress of every element against FEBio, at every time step of both steps |
| `sh_lee_sacks_pressure` split at a time step into two steps | In the test | The run and the reverse sweep across a boundary | Displacements equal to the one-step run, and the gradient to the one-step gradient, within a stated tolerance (section 12) |
| Every one-step test, and both closures | Existing | One step as the special case | Unchanged results |
| The activity table, and the masks laid on the entries | Unit tests | The replay of section 3 on small hand-made models | Against the kinds written out by hand |

### The FEBio runs behind this note

Made on November 28, 2026 with FEBio 4.13.0 built from source at `e4df3f8` on the GPU workstation (`tools/build_febio.sh`): the build without MKL, whose default linear solver is skyline and which the stored small-problem references were made with. A second build on the same machine, with MKL and Pardiso as its default solver, was used as a cross-check on the third input and gave the same nodal displacement, velocity and acceleration to 1e-13. Each input is `ms03.feb` of the suite at `986005f` with a node log of `ux;vx;ax` at node 7 added and the change named. They are not stored references yet; `bk_two_step_fix` above would make them so.

| Variant of `ms03` | Change | Seen | MD5 of the input |
| --- | --- | --- | --- |
| Unchanged | None | At time 1, the start of the dynamic step, velocity and acceleration are zero; the released face then moves under the elastic force (ST4) | `08cd90999b9f30b452880a2ebe8900ff` |
| Fixed in step 2 | A `zero displacement` on x of the prescribed face, declared in step 2 | The face is at 0.1 at time 1 and at 0 at time 1.5; its reported velocity alternates and its acceleration grows (ST3; section 3, point 3) | `2aed9032cea8ecb96a5a01f97fb7947a` |
| Overlap | A `zero displacement` on x of the prescribed face at the top level | Identical to the unchanged input: prescribed in step 1, open in step 2 (ST5) | `1f7cdb2832201d6b7f1fd2797a5e7fb2` |

A second set, on November 29, 2026, with the same two builds, for the overlap the other way round: the prescribed displacement of `ms03` moved to the top level, and a condition of step 1 on the same components. From the source, the end of step 1 opens the components (`FEFixedBC::Deactivate`, `FEPrescribedNodeSet::Deactivate`) while the top-level condition still acts and still writes its value to the nodes at every update (`FEPrescribedNodeSet::Update` from `FESolidSolver2::UpdateKinematics`), so the components have an equation and a prescribed value at once.

| Variant of `ms03` | Step 1 declares | Seen, the same in both builds |
| --- | --- | --- |
| Prescribed at the top level only | Nothing | Normal termination, 60 time steps: the face follows the curve and is held at 0.1 through step 2 |
| With a fixed condition | A `zero displacement` on x of the same face | Step 1 as above (the fixed condition takes nothing: the components are prescribed). Error termination after 5 time steps of step 2, with the face still reported at 0.1 |
| With a second prescribed condition | A `prescribed displacement` on x of the same face, at twice the value | The face follows the step's condition to 0.2, returns to 0.1 in the first time step of step 2, and the run ends in error there |

So there is no FEBio result to follow, and the coverage report refuses such a model from the step after (`model/activity.py`, `coverage_rows`), with the advice to declare the prescribed condition in the steps where it acts.

## 11. Depends on

Numbering by (node, variable) with masking (R1) and the `Term` contract (R2) of the [run path](run_path.md#12-decision-points). The constant body force, load curves on parameters and body loads on an element set ([dynamics](dynamics.md)), which are built in the same functions. FEBio's quasi-Newton strategies ([run path](run_path.md)), for the iteration counts of the `ms` problems.

## 12. What was built and measured

Built with the pull request that adds this note, on November 28 and 29, 2026. In double precision, on CPU and on a GPU (Quadro RTX 8000, `cuda:0`) of the same workstation. FEBio references: 4.13.0 at `e4df3f8`, built there without MKL.

### Built

| Piece | How | Where |
| --- | --- | --- |
| Which record acts in which step; the kind of every component per step | The replay of section 3, once, on the host | `model/activity.py` |
| The coverage report per step | A block per step after the rows; a row where a late fixed condition returns components to zero, one where overlapping conditions follow FEBio's order, and a refusal where a prescribed condition is left acting on components that the end of a step has opened | `compiled.py`, `coverage.py` |
| Masks per step | One `StepFields` per step in the field table; `set_step` makes one current | `discretization/fields.py` |
| Terms per step | `Term.steps`, set by `build_system` from the activity table after a builder returns. `System.terms` is the list of those acting, `System.all_terms` the whole. The matrix pattern is that of all terms; a term that does not act holds zeros | `assembly/system.py`, `analysis/steps.py` |
| The step in the system | `System.set_step`: the mask on the device, the acting terms and mass damping loads, the time integration of the step or none | `assembly/system.py` |
| `run` over steps | A loop around the earlier body: per step its `Control`, its Newton settings and a new strategy object, its time stepper, its end time. `enter_step` hands the State on, with velocity and acceleration zero after a static step | `analysis/steps.py` |
| A fixed condition from a later step | For the first time step of the step its components are prescribed, with the value zero, then fixed. The solver is not changed for it. FEBio's kinematic update sees the move in that time step, and so does this | `discretization/fields.py`, `run` |
| The reverse sweep | Each State carries its step; the sweep sets the system to it. A static state passes nothing back; velocity and acceleration sensitivities end at a static to dynamic boundary | `sensitivity/over_steps.py` |

`analysis/choices.py` is unchanged. `solve_step` changed in one line: the State of a static time step now carries its `dt`, which the damping stiffness of a static step needs (below) and which nothing else reads in a static step. No registry was built (ST1): `build_system` gained one helper that pairs each record with its steps, and one assignment per branch.

### Measured

The numbers in the second table below are what was observed on November 28 and 29, 2026, on these two devices. They are not, as such, what the tests rely on. Parallel execution can add sums in another order from run to run, on a GPU and in FEBio's own builds (advice of the FEBio team), so no test compares two runs bitwise. The aim is a test that fails on a real regression and not on round-off: a check stays sharp where the arithmetic is deterministic, and has an allowance only where movement is expected, sized from what was measured. What the tests assert:

| Compared | In the tests | Why |
| --- | --- | --- |
| The activity table, kinds, masks, index arrays, rows of the coverage report | Exact | Integers and tables, no computed floating-point value |
| What a term that does not act adds | Exact: its blocks hold zeros, and it is not among the terms summed | A true zero |
| The system with and without such a term | Residual and reaction forces exact on CPU, 1e-12 on the GPU; tangent 1e-12 of the largest entry | Serial arithmetic on CPU; atomic accumulation on the GPU (4e-14 observed); the zero blocks change the order of sums in the matrix |
| Displacement, velocity, reaction and stress against FEBio on the generated inputs | 1e-9 of the largest value; the shell patch on the GPU 1e-7 | A factor of 50 on what was observed on CPU; the shell patch on the GPU reached 1e-8, so it gets the input's `dtol` |
| Two runs that do the same operations (a load in the model or in a step) | 1e-11 of the largest displacement | Identical on CPU, 1e-15 on the GPU; not asserted bitwise |
| One step against the same step split in two | 1e-10 of the largest displacement | The same arithmetic in another grouping, on runs converged to `dtol` 1e-11 |
| Solution norm of a suite problem on FEBio's path | 1e-10 on CPU, 1e-6 on the GPU | 7e-13 observed; on the GPU a count can move and the norm with it |
| Solution norm of a suite problem with full Newton | 1e-4 to 5e-3 by problem | FEBio's `dtol` of 1e-3 carried through a free vibration |
| Iteration counts of a short run (a few per time step) against FEBio | Exact on CPU; within 1 on the GPU | Serial arithmetic on CPU; the order of sums varies on the GPU |
| Iteration counts of a run of hundreds of iterations against FEBio | Within 2 on every device | The suite's stored counts are from another machine and build, and FEBio's counts move between its builds |
| Number of time steps against FEBio | Equal where the input sets it; within 1 with a time stepper | The step size of a time stepper follows the iteration counts |
| Gradients against central differences | 1e-6 of the largest sensitivity | The finite-difference step |

| Case | Result | Where |
| --- | --- | --- |
| Suite `ms01`, `ms02`, `ms03`, `ms05`, with FEBio's strategy (`nonlinear="input"`; the inputs ask for BFGS) | FEBio's time steps (60, 60, 60, 50) and FEBio's iterations (243, 244, 130, 214), observed equal on CPU and on the GPU. Solution norm within 7e-13 of the stored value | `tests/test_steps.py` |
| The same four with full Newton (`nonlinear="newton"`) | FEBio's time steps; 187, 180, 120 and 163 iterations; norm 1.2e-3, 1.5e-3, 1.8e-5 and 7.4e-5 from the stored value, which is FEBio's `dtol` of 1e-3 carried through a free vibration | Same |
| `bk_two_step_fix`: one hex8, a component fixed at the top level and prescribed in step 1, a fixed condition from step 2 on a face that has moved, static then dynamic | Displacement and velocity at the logged node within 2e-11 of FEBio's log, which has 12 digits, and stress to 1e-10. This covers ST3, ST4 and ST5 at once: the face returns to zero, the dynamic step starts from rest, the overlapped face is free in step 2, and the velocity of the fixed component alternates as FEBio's does. FEBio's iterations in every time step but one: the time step that returns the face to zero takes 2 here and 3 in FEBio, whose first iteration there is solved before the nodes move. Here the move is a prescribed increment of the first iteration. The same on both devices, so not round-off | Same |
| `sh_two_step_pressure`: the Lee-Sacks shell patch, an edge released and a nodal force declared in step 2, static then dynamic with mass damping | With the damping stiffness of FEBio 4.13.0 (`"febio-4.13"`): FEBio's iterations in every time step (48 in the static step, 318 in the dynamic one), and displacement and stress to 1.3e-12. This needed one thing found by tracing the counts: FEBio adds the stiffness of the mass damping load to its tangent in a static step too, where the damping force is zero (`FESolidSolver2::StiffnessMatrix` asks every active body load, and `FEMassDamping::stiffness` gives C/dt). Without it the static step takes 33 iterations, here and in FEBio when the damping is declared in step 2 only. With the default damping tangent the static step has none of it and reaches the same state in 33. FEBio at `e71ed38`, with the corrected stiffness, takes 54 in the static step and, as the default here, 157 in the dynamic one ([dynamics.md](dynamics.md#febio-with-the-corrected-damping-stiffness)) | Same |
| `bk_two_step_contact`: the contact potential declared in step 2 | No force in step 1 though the blocks come within `R_out`; reaction on the driven face to 4e-12 and stress to 3e-12; FEBio's 80 iterations (observed equal) | Same |
| `sh_two_step_held_map`: 17 boundary nodes moved by three `NodeData` maps over step 1 and held through step 2, 7 pinned, both steps dynamic with mass damping | With FEBio's BFGS settings and the damping stiffness of FEBio 4.13.0: FEBio's iterations (171 in step 1, 277 in step 2, observed equal on CPU and on the GPU), displacement to 3e-12 and stress to 1.4e-12 of the largest value. With the defaults of a run (the exact damping tangent; the input asks for `max_ups` 0): 40 and 79 iterations, and the same states to 1.5e-8, inside the input's `dtol` of 1e-7. The moved nodes are on the map at every state of step 2. With the same conditions declared inside step 1 the boundary leaves the map in step 2, as FEBio's rule says. Two things the case showed. The back face must be prescribed with the front face: FEBio's director is D0 + u - su (`FESSIShellDomain.cpp`), so a moved node whose shell displacement stays fixed at zero has its director sheared by the whole displacement. And a flat patch whose boundary is drawn in buckles (FEBio does not converge at the last time step of step 1 on the first draft of this case), so the patch is a dome | `tests/test_two_step_held_map.py` |
| One step split into two steps of the same kind, static and dynamic | Displacements equal to the one-step run to 1e-12 | Same |
| The gradient across the split | Equal to the one-step gradient to 1e-9, and to central differences to 1e-6 | Same |
| Gradients across a static to dynamic boundary: `bk_two_step_fix` (through the release, the face returned to zero and the dynamic steps) and the shortened shell case (with a load that acts in step 2 only) | Adjoint against central differences of the whole run to 1e-6 of the largest sensitivity of each parameter set | Same |
| The pattern with a term that does not act | The pressure of step 2 has its blocks in the matrix of step 1, as zeros; the number of blocks is the same in both steps | Same |

### Not built, or not checked

- A `sliding-elastic` interface declared in a step after the first: refused by the coverage report. FEBio's work at activation (`FESlidingElasticInterface::Activate`) is built for the undeformed state only and was not compared for a later start. A `slide-line` constraint of a step is in a `Constraints` section, which is refused (next point).
- A prescribed condition of the top level with a condition of a step on the same components: refused by the coverage report from the step after, since FEBio 4.13.0 ends in error there (the runs of November 29 in section 10).
- An `Initial`, `Rigid` or `MeshAdaptor` section in a step, and a `prescribed rotation` with `relative`: refused by the coverage report. A `Constraints` section in a step is read since December 2, 2026 for the `linear constraint` set and the `node distance` ([constraints.md](constraints.md), section 8); the other constraint types are refused there. A static step after a dynamic one runs since December 2, 2026 (section 13).
- Results hold no entry for an interface in the states of a step in which it does not act.
- The TPVR inputs, with several steps, need other pieces first, so the first application run over several steps is still ahead. `Dilation_Mitral.feb` (one step, with a contact potential declared in it) is read by the coverage report since November 29 ([valve_workflow.md](valve_workflow.md), section 7); no run of it is held by a test. Rigid conditions declared in a step are read since November 29 for a body the input moves (`rigid_fixed`, `rigid_displacement`, `rigid_rotation`; `bk_rigid_lid_moved` runs four steps against FEBio and `bk_rigid_lid_top_level` conditions of the model beside those of two steps, with FEBio's rule that a step which prescribes a rotation sets the body's fixed rotation components to zero, and FEBio's way to keep them instead, all three prescribed with `relative`; [constraints.md](constraints.md)).
- A dynamic time step in which nothing moves and no load acts. Looked into on December 4, 2026 (`sh_two_step_idle_map`, `tests/test_idle_dynamic_step.py`). The convergence test here is FEBio's (`FESolidSolver2::Quasin`, read at `e4df3f8`), unchanged: the residual of a state at rest is round-off, the reference norms of the time step are taken from it, so the relative tests on residual, energy and displacement compare round-off with round-off, and what converges the time step is the absolute test, a residual norm below `min_residual` ("No force acting on the system"). On the small case (a 36-shell dome, ten idle dynamic time steps) the round-off residual is 1e-22 to 6e-21, below the input's 1e-20: FEBio 4.13.0 and this code take one iteration in each idle time step, on CPU and on a P100, and the same 312 iterations in the loaded step. On the band input at a = 0 (7,200 shells) the round-off residual is 1e-21 to 1e-18: FEBio 4.13.0 (MKL Pardiso, 8 threads) fails its first time step, cuts it five times and ends in error termination after 101 s; this code converges two time steps and stops in the third. So neither code runs that input, for the same reason. Nothing was changed in the solver: making it run would take a tolerance of our own, or a change to the input (its `min_residual`, a static first step, or no reduction step when nothing is reduced), which is the generator's choice and not the library's.
- A model whose steps are all static and that has a `mass damping` load: FEBio's tangent has the damping stiffness there too, and this code builds no mass for such a model, so with `damping_tangent="febio-4.13"` its iteration counts can differ from those of FEBio 4.13.0. With the default, a static step has nothing of the load in its tangent, in any model, and its counts can differ from FEBio's (question 8 of [deviations.md](deviations.md#5-questions-these-raise)). The solution is not affected, and the coverage report of such a system has a row that says so.
- FEBio's iteration count in the one time step that returns a late fixed face to zero (3 against 2 here): matching it would mean a first iteration that leaves the move out, inside `solve_step`.

## 13. A static step after a dynamic one

Built December 2, 2026 (Handoff K, K3-2; decision ST6), to FEBio at `e4df3f8`. No suite input has this order; three small inputs were generated and run in FEBio 4.13.0.

### What FEBio does

`FESolidSolver2.cpp` tests the analysis type of the current step in five places: where the time integration parameters are set (`Init`; a static step sets alpha_f and alpha_m to 1 and leaves `beta` and `gamma` as the input has them), where initial accelerations are solved (`Init`: a dynamic step at time zero only), where velocity and acceleration follow the displacement (`UpdateKinematics`), where the mass enters the stiffness (`StiffnessMatrix`) and where the inertial forces enter the residual (`Residual`). It does not test it in `PrepStep`. From that:

| Item | In a static step that follows a dynamic one | Source |
| --- | --- | --- |
| Nodal velocity and acceleration | Not reset. In every time step the predictor is applied, a = (1 - 1/(2 beta)) a_n - v_n / (beta dt) and v = v_n + ((1 - gamma) a_n + gamma a) dt, and nothing corrects the result for the displacement. With the defaults (beta 1/4, gamma 1/2): v = -v_n, the velocity changes sign in every time step, and a = -a_n - 4 v_n / dt. `beta` and `gamma` are the static step's own solver parameters; the rules of `rhoi` are applied to a dynamic step only | `PrepStep`, `UpdateKinematics`, `Init` |
| Inertial force, mass in the stiffness | None | `Residual`, `StiffnessMatrix` |
| `mass damping` | A body load is added to the residual in every analysis type, and `FEMassDamping::force` is C times the velocity of the material point. The solid and shell domains set that velocity only in a dynamic step (`m_update_dynamic`), so in the static step it is what the last dynamic time step left: a constant force for the whole step. The three-field solid and the truss domain set it in every analysis type, from the nodal velocity, which the predictor changes in every time step | `FESolidSolver2::Residual`; `FEMassDamping::force`; `UpdateElementStress` of `FEElasticSolidDomain`, `FEElasticShellDomain`, `FE3FieldElasticSolidDomain`; `FELinearTrussDomain::Update` |
| Its stiffness | C/dt per unit mass in FEBio 4.13.0, as in every static step (section 12); followed with `damping_tangent="febio-4.13"` only | `FEMassDamping::stiffness` |
| A dynamic step after it | Starts from the velocity and acceleration the static step left on the nodes; no initial acceleration is solved | `Init` |

So the static state is not that of the loads alone when a `mass damping` load acts in the step: it holds a force of C times the mass times a velocity from the dynamic step. On the shell patch below the center deflection at the end of the pressure ramp is 2.4483 with the load and 2.4456 with C near zero in the same two steps. This is FEBio's result, followed; an input that wants the static state of the loads alone declares the damping in the dynamic step.

### What was built

| Piece | How |
| --- | --- |
| The State of such a time step | `v` and `a` hold FEBio's nodal values, by the kernel of the dynamic update with the displacement of the start of the time step (`analysis/dynamics.py`, `static_predictor`), with `beta` and `gamma` of the static step's solver record. `v_material` holds the velocity the solid and shell material points keep, that of the last dynamic time step. There is no `a_mass`, and the system has no time integration in the step, so no mass enters |
| Mass damping | `System._static_damping_residual`: the force through the mass blocks, with `v_material` on the blocks of solid and shell domains and `v` on those of three-field solids and trusses (`Term.static_velocity_update`). The reaction force at a prescribed component counts it, as in a dynamic step |
| Outputs | Velocity and acceleration of the static states are written, as FEBio writes them |
| Restart | `v_material` is in the state file |
| Coverage | The row "STATIC after DYNAMIC" says what happens to the velocity and to mass damping. A model with beams since December 6, 2026 (below) |
| Gradients | Refused (`run_gradient`, `parameter_gradient`, `run_sensitivity`): the residual of the static step reads a velocity that earlier states set, and no sweep follows that |

**Beams (December 6, 2026).** FEBio's predictor in `FESolidSolver2::PrepStep` runs on the angular velocity and acceleration of a beam node too, in the material frame of the node's rotation; the rule is linear and the frame orthogonal, so it is the spatial rule `static_predictor` already applies to every entry. What was missing was the beam's side: its inertial force and stiffness read `state.v`, which a static step after a dynamic one has, and the step's time integration, which it has not. They are now taken in a dynamic step only, as FEBio calls `InertialForces` in a dynamic analysis only. Against FEBio 4.13.0 (e4df3f8, MKL) on `bm_static_after_dynamic` (the cantilevers of `bm_cantilever_3d`, dynamic, static, dynamic): 1.8e-12 of the largest displacement and FEBio's iterations in each of the 15 time steps, the third step starting from what the predictor left (`tests/test_static_after_dynamic.py`, `BeamTests`). The `invariant-beam` runs the same sequence. Gradients through such a run: the sweep follows a static step after a dynamic one since the same day, but for a mass damping load acting in it ([sensitivity.md](sensitivity.md), section 5).

### What was measured

FEBio 4.13.0 at `e4df3f8`, on CPU and on `cuda:6` (Tesla P100, cuDSS), December 2, 2026, with the value of FEBio 4.13.0 in every area (`**FEBIO_4_13`).

| Input | Steps | Iterations per step, here and FEBio | Agreement |
| --- | --- | --- | --- |
| `sh_two_step_dynamic_static`: the Lee-Sacks shell patch, pressure ramp, mass damping C = 3000 | Dynamic (10 time steps, ending in motion), static (3) | 218 and 23; 218 and 23, the same in every time step | Displacement, velocity and acceleration of the center node and the stress of every element, at every state, to 3e-12 |
| `bk_three_field_dynamic_then_static`: one three-field hex8, pressure, mass damping | Dynamic (10), static (4) | 70 and 136; 70 and 136 | To 2e-12 |
| `ch_truss_dynamic_static_dynamic`: a block on four trusses, mass damping on both | Dynamic (8), static (4), dynamic (8) | 47, 248 and 48; 47, 248 and 48 | To 2e-12 |
| `ve_block_dynamic_then_static`: 12 hex8 of FEBio's `viscoelastic` under a held force, no damping (`cuda:7`) | Dynamic (6, ending in motion), static (6) | 18 and 22; 18 and 22, the same in every time step | To 2e-12 |

The last row is a material with history at the integration points ([materials.md](materials.md)). Nothing in the static predictor touches that history: the domain commits it at the end of every converged time step, of either kind of step, and the first static time step starts from what the last dynamic one committed, with its own time step size in the update. That is FEBio's order too (`FEMaterialPointData::Update` in `PreSolveUpdate`), and no code was needed for it.

Two static steps take many iterations (34 and 62 a time step): the tangent of FEBio 4.13.0 has the damping stiffness there (question 8 of [open_questions.md](open_questions.md)) while the force does not depend on the displacement, so the iteration converges linearly, and with the 25 reformations the other small inputs allow FEBio stops in the first static time step. Those two steps set `max_refs` to 2000.

A static time step in which nothing changes (the load is constant and the damping force is frozen) is converged before it starts, and its iteration count is then decided at the threshold `min_residual` by round-off: FEBio took 2 and 1 iterations in two such time steps of a longer version of the shell input, and this code 4 and 13, with the same state to 2e-12. The stored input ends where the ramp ends.

## 14. Initial conditions: the `Initial` section

December 6, 2026 (Handoff AG, piece AG5). Read from FEBio develop at `a2a2bda` and compared with it (MKL Pardiso). Code: `analysis/initial.py`.

### What FEBio does

| Type | FEBio | What it does |
| --- | --- | --- |
| `velocity` | `FEInitialVelocity` (an `FENodalIC`) | `FENodalIC::Activate`, when the model is activated and before the solver initializes, writes `value` into the velocity degrees of freedom (vx, vy, vz) of every node of the node set. The first time step's `PrepStep` takes them as the velocity it starts from (`m_vp`), and the output at time zero shows them |
| `shell velocity` | `FEInitialShellVelocity` | The same for svx, svy, svz, the velocity of the back face of a shell |
| `prestrain` | `FEInitialPreStrain` (`init` 1, `reset` 1 by default) | At activation, at every point of every part with a prestrain material: the prestrain gradient becomes the deformation gradient F there (`init` 1), or the correction is multiplied by it (`init` 0), and F is set to the identity. With `reset` 1 every node's reference position becomes its current one and its displacement zero |

The initial accelerations of a dynamic step at time zero (`InitAccelerations`) come from the loads alone. The velocity does not enter them: a mass damping load reads the velocity of the material points, which have none before their first update (confirmed by `bk_initial_velocity_damped`, below).

### What was built

- `velocity` and `shell velocity` of the top-level `Initial` section, with a value of three numbers: written into `State.v` at time zero, at the entries of `displacement` or `shell displacement` of each node of the set, in file order, after the initial accelerations and before the state at time zero is written. A node held by a fixed condition takes the velocity too, and it evolves as FEBio's does (compared on a run with the condition on every node of the column, not stored).
- The coverage report has a row for each initial condition (`inspect(initial_support=...)`).

### Refused

- **`prestrain`.** It needs a change of the reference configuration of the whole mesh during a run (with `reset`): every term's reference geometry (domains, surfaces, contact, shell directors) is built once here. Taking F into the prestrain is close to what the `prestrain` constraint already writes per point ([prestrain_constraints.md](prestrain_constraints.md)), but without the reset the next step would be solved from a reference that FEBio has moved. At the top level, where F is the identity, FEBio's `init` 1 would set the prestrain of every point to the identity, discarding the input's. Neither use is built; the condition is refused with that reason.
- A value given as a map or math; a model whose first step is static (no velocity is kept in a static step here; FEBio carries it through with its predictor); a node of a rigid body; an `Initial` section inside a step (FEBio activates it when the step starts); the other initial conditions (`FEInitialDOF` and those of other modules).

### What was measured

Cases of `references/small_problems/generate_loads_initial.py`, references in `febio_dev/`, twenty dynamic time steps of 0.05 (`tests/test_initial_conditions.py`):

| Case | What it holds | Iterations per time step, FEBio and here | Agreement (CPU and Quadro RTX 8000) |
| --- | --- | --- | --- |
| `bk_initial_velocity` | A column of two hex8, the top nodes started at (0.5, 0, 0.1) | 2 in each; the same | Displacement and velocity 1.0e-12, stress 8e-13 of the largest value |
| `bk_initial_velocity_damped` | The same with mass damping C = 2 | 2 in each; the same | 1.1e-12, 1.2e-12 |
| `sh_initial_shell_velocity` | 3 x 3 quad4 shells, one edge clamped, velocity (0, 0, 0.3) and shell velocity (0, 0, 0.2) | 3 in each; the same | 1.2e-12, 7.6e-13 |

The FEBio test suite has two inputs with an initial velocity, `dy09` and `ex02`; neither runs here (`sliding-facet-on-facet` contact, and the explicit solver), and none with an initial prestrain.

### Gradients

None with respect to the initial velocity: it is data of the State at time zero, which the reverse sweep takes as given. The gradients of a run that starts with it are those of any dynamic run: with respect to the damping coefficient and the material parameters through the twenty time steps of `bk_initial_velocity_damped`, the reverse sweep agrees with central differences to 1e-6.

