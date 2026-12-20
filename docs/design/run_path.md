# Run path: from a compiled model to a result

Draft v0.3 for discussion, November 26, 2026. For Steve Maas, Jeff Weiss, Ryan Black and the Warp team. The [design overview](overview.md) shows where this sits among the other pieces.

**Status, November 27, 2026.** The template was merged to `main` (pull request 6) with the pieces it builds on, and has been run on CPU and on a GPU. It is still a template: the decision points of section 12 are open. The text below is the draft as reviewed, updated where the merge changed a fact.

**Status, November 28, 2026.** Three things were added to the contract of this note by the templates that followed, without changing what is described below. `State` carries velocity, acceleration and the step size in a dynamic step ([dynamics.md](dynamics.md)). A `Term` may give its consistent mass as one number per stiffness block (`mass_coefficients`), which the system applies through the block buffer. A term whose pattern follows the solution (contact) keeps its blocks in a matrix of its own (`contact_matrix`), which the system adds to the structural matrix before the solve ([contact_in_run.md](contact_in_run.md)). `run` and `solve_step` take a dynamic step by the same loop. With one step, loads written inside the step are built as loads of the model.

**Scope.** The structure that takes a model and drives it through steps to a result: unknowns, terms, the Newton step, the step driver, and gradients. It is shown on the basic example Steve suggested (one element, one material, prescribed nodal displacements, with free unknowns and a Newton solve), and on one element under a pressure load, which is the standing case for checking gradients.

**Not in scope of this note.** Dynamics, contact in a run, springs, shells beyond quad4, performance tuning. Each has a marked place to attach. When this was written none had an implementation; dynamics, contact in a run, springs and trusses have one since November 28, each described in its own note.

**What it replaces.** The test fixture of pull request 5 (`compiled.py`, `analysis/static.py`), which ran the basic example in one piece. The model, reader, writers, material layer and contact are used unchanged.

**Layout.** This note follows the layout of the design set: a flow diagram, what has been explored, and decision points with options and a proposal (section 8 for what was explored, section 12 for decision points). The [design overview](overview.md) shows where it sits, [remaining areas](remaining_areas.md) lists every decision by reviewer, and the [work plan](work_plan.md) says what depends on it.

## 1. Summary

- **The rule followed.** FEBio decides what goes in and what comes out: input files, formulations, parameters and defaults, result files, and the reference every result is compared with. The internals are built for Warp: flat device arrays, one kernel per batch, a matrix whose pattern is fixed, and state kept apart from the model so a solve can be differentiated.
- **The solver sees a field table and a list of terms, and nothing else.** Solid and shell domains, trusses, springs, pressure, nodal loads, a constant body force, the contact potential, the `sliding-elastic` interface and the `slide-line` constraint are terms today.
- **Warp's own pieces are used where they fit.** Block sparse matrices with a reusable pattern map, the iterative solvers, the tape, and `warp.fem`, which now provides the tet4 element and a second, independent hex8.
- **Gradients are part of the structure.** A gradient with respect to any number of parameters costs one transpose solve and one reverse pass of the residual, with the same kernels as the forward solve. The solve can sit on a `wp.Tape` as one step, so it composes with other Warp kernels.
- **Newton and the adjoint do not always want the same tangent.** FEBio's default pressure stiffness is a symmetrized form. Newton uses it; the adjoint asks each term for its exact tangent.
- **Checked against FEBio** on nine inputs, to 4e-12 where FEBio's log data is available (section 8), with the same Newton iteration counts.
- **Newton, the physics library, is kept in view.** The step is a function from one state to the next, as Newton's solvers are. Section 6 lists what Newton expects and where this stands.

## 2. The path

```mermaid
flowchart TB
    feb([".feb"]) --> read["read_feb<br/><i>pull request 5</i>"] --> model["<b>Model</b>"]
    model --> build["<b>build_system</b><br/><i>analysis/steps.py</i>"]

    subgraph system["System, on the device"]
        fields["<b>FieldTable</b><br/>entries =<br/>(node, variable)<br/>free, fixed,<br/>prescribed<br/><i>discretization/<br/>fields.py</i>"]
        terms["<b>Terms</b><br/>domains: Brick, FemSolid,<br/>Truss, Discrete<br/>loads: Pressure, NodalLoad,<br/>BodyForce<br/>contact and constraints:<br/>ContactPotentialInRun,<br/>SlidingElastic, SlideLine<br/><i>assembly/system.py</i>"]
        blocks["One block buffer,<br/>one pattern map"]
    end
    build --> fields & terms
    terms --> blocks
    mat["Material layer<br/><i>pull request 2</i>"] --> terms
    wfem["warp.fem"] --> terms

    system --> run["<b>run</b>: analysis steps<br/>in sequence,<br/>time step controller<br/><i>analysis/steps.py</i>"]
    run --> newton["<b>solve_step</b>: Newton or a<br/>quasi-Newton strategy,<br/>line search<br/><i>solvers/nonlinear/<br/>newton.py</i>"]
    newton --> lin["<b>solve</b>:<br/>warp.optim.linear,<br/>sparse LU on the host,<br/>cuDSS<br/><i>solvers/linear/</i>"] --> newton
    newton --> state["<b>State</b><br/>one per converged time"]
    state --> results(["Results, .xplt,<br/>log data<br/><i>pull requests<br/>5 and 45</i>"])
    state --> adj["<b>adjoint</b>,<br/>on a wp.Tape;<br/>reverse sweep<br/>over steps<br/><i>sensitivity/</i>"]
```

| Here | FEBio | What is the same | What differs |
| --- | --- | --- | --- |
| `FieldTable` | `DOFS`, `FESolver::InitEquations` | Variable names; free, fixed, prescribed | Numbered by (node, variable); constrained components masked, not removed |
| `Term` | `FEElasticDomain`, `FEModelLoad`, `FEContactInterface` | What each computes; the sign | One contract for all of them |
| `BrickDomain` | `FEElasticSolidDomain`, `FEElasticShellDomain` | Update, internal force, stiffness; integration points | Flat point data; one kernel set per material tree |
| `FemSolidDomain` | `FEElasticSolidDomain` on hex8 and tet4 | Element, node order, integration rule | Integrated by `warp.fem` over the reference configuration |
| `PressureLoad` | `FEPressureLoad`, `FESurface::LoadVector`, `LoadStiffness` | Parameters and defaults; load vector; both stiffness forms; 2x2 Gauss on quad4 facets; shell front and back face | The pressure is a device array; an exact tangent on request |
| `System` | `FEModel` as `FESolidSolver2` uses it | The three passes | Holds no application knowledge; one block buffer |
| `solve_step` | `FENewtonSolver::SolveStep`, `FESolidSolver2::Quasin` | Prescribed displacements; `dtol`, `etol`, `rtol`, `min_residual`, `max_refs` | The input's strategy by default, with FEBio's line search: full Newton and FEBio's quasi-Newton strategies as `Strategy` objects beside it ([linear_solve.md](linear_solve.md), section 6) |
| `run` | `FEAnalysis`, `FETimeStepController` | Control settings; retries; must points | A step maps one State to the next |
| `parameter_gradient`, `solve_on_tape` | none | | Added |

**Run files.** `febio_warp run` also takes a TOML run file in place of an input (`runfile.py`): the input (a path, or a file of the FEBio model repository with its sha256), the preset and choices, the device, the linear solver, the output, and `[control]`, which sets `dtol`, `etol` or `dtmax` in every analysis step, or removes the time steppers, or ends the run with a given step. With `reference`, a plot file of FEBio's run of the input, the run ends with the largest difference of the displacement at each time both hold. The file is read into the same `Model` before `build_system`, so nothing after it differs from a run of the edited input. The command line comes after the file. The device `"auto"` is Warp's preferred device; a GPU that the installed Warp cannot compile for (the CUDA 13 wheel on a GPU older than sm_75) gives the CPU, with one line that says so.

## 3. One Newton iteration

```mermaid
sequenceDiagram
    participant N as solve_step
    participant S as System
    participant T as Terms
    participant L as Linear solve
    Note over N,T: point data is current<br/>from the previous iterate
    Note over N,L: with FEBio's strategy the next three calls<br/>happen only at a reformation, and the solve is<br/>a back substitution with update pairs around it
    N->>S: tangent(state)
    S->>T: linearize
    Note over S,T: each term fills its slice<br/>of the block buffer
    N->>S: mask, constrain
    N->>L: solve
    L-->>N: increment
    Note over N,T: the line search repeats the next<br/>three calls at each trial step length
    N->>S: update(state)
    S->>T: update
    Note over S,T: kinematics and material<br/>at the trial increment
    T-->>S: status code
    N->>S: residual(state)
    S->>T: residual
    N->>N: apply the increment
    N->>N: norms, tests
```

### A failed time step

Added December 17, 2026 ([restart.md](restart.md), section 10). Every failure of an attempt is a `SolveError` from `solve_step`: the reformation limit, the step limit of a contact potential, a residual or solution that is not finite, `max_residual`, or one raised below Newton (a negative Jacobian, the line search). `run` catches it and calls `roll_back(system)`, which returns every acting term to its last converged state (`Term.rollback`), and the prestrain constraints of `System.augmentations` to their corrections of that state, and then retries with a smaller step or ends the run. That is the one place: Newton itself undoes nothing, and keeps the State it started from. A retried attempt also starts each term's time step anew (`Term.begin_time_step`). What FEBio's dump does not restore stays as the failed attempt left it, as in FEBio: the points of a `linear-beam` with `beam_retry="febio"`, and the facet of an edge node of the edge-to-surface sliding contact. The rigid lock and the revolute joint also keep the failed attempt's multipliers, which FEBio's dump restores: held for a decision ([restart.md](restart.md), section 10, D2). For tests, `system.fault` (`Fault` in solvers/nonlinear/newton.py) makes a chosen attempt fail at a chosen iteration by a chosen kind of error.

### What a run hands back

Added December 17, 2026 (Handoff BG, part BG2; [restart.md](restart.md), section 11). Nothing downstream has to read a traceback or the log's text:

- **Counts.** `Results.counts` holds a `StepCounts` per analysis step run: the time steps that converged, the Newton iterations of every attempt (failed ones too, as FEBio's total counts them: `FEAnalysis::Solve` adds the solver's `m_niter` after each attempt; one per iteration line of the log) and the retried attempts.
- **A callback.** `run(system, ..., on_state=f)` calls `f(state)` with each converged device State, the state at time zero included, once its restart record is made. The record is made at every converged time step, where FEBio writes its dump; with `PLOT_MUST_POINTS` the list that `keep_states=True` returns still holds the state at time zero and the must points.
- **No list without `keep_states`.** The run holds the last converged State only, so the device memory of a run does not grow with its time steps.
- **Every exit.** A `SolveError`, an interrupt (`KeyboardInterrupt`), an error of the callback or of the device: the exception goes on to the caller with `state` (the last converged State, with its record: `run(system, start=err.state)` continues from it), `converged_time`, `failed_time` (the attempt being solved, or None between time steps), `counts` and `results` (the states FEBio's plot file of a failed run holds). Nothing is caught and dropped. After an exception inside a time step the terms return to the last converged state, as after a failed attempt (`roll_back`).
- **The command line.** On any exit that is not a normal end, `python -m febio_warp run` writes the plot file and the log data of the states so far, and the last converged State beside them as `<output stem>.failed.npz` (`write_state`; `read_state` reads it), says in one line what it wrote, and exits with the exception. A termination signal (SIGTERM) ends the run as an interrupt.

### A time step at rest

When a time step begins at rest (a dynamic step whose loads are held, after the motion has ended), the residual is round-off and so is every increment. The relative tests (`dtol`, `etol`, `rtol`) then compare round-off with round-off and are met only by chance; FEBio's absolute test, `min_residual`, is the one that ends such a time step (`tests/test_idle_dynamic_step.py`). Where the round-off of the residual is above `min_residual` (a large or stiff model), the time step uses every reformation and ends in "no convergence". The convergence tests are FEBio's and stay so. What this code adds is the cause in the error: when every attempt at a time step ended in `max_refs` with the first increment at most 1e-12 of the displacement the attempt started from, the message says the model was at rest. The recipe:

1. End the step when the motion ends: fewer time steps, or a step that ends at the time the model comes to rest.
2. Or set `min_residual` above the round-off of the residual (the log's `R` at the first iteration of such a time step), so that the absolute test ends it.
3. Or ramp a load to the end of the step, so the step has motion to resolve.

Measured on a cantilever of ten hex8 elements (E = 1e6), bent in a static step and held in a dynamic one (`tests/test_run_handback.py`, `AtRest`): the first increment is 8e-16 of the displacement on the CPU and 1e-15 on a GPU; in a step that moves and fails, 0.11.

## 4. Internals built for the device

### Unknowns by (node, variable)

An entry is one node and one FEBio variable (`displacement`, `shell displacement`), holding a 3-vector. The solution is one array of 3-vectors and the matrix has 3x3 blocks.

- Warp's sparse matrix stores fixed-size blocks, and its solvers and preconditioners work on them directly.
- The contact draft already assembles 3x3 blocks, so contact and structure share one layout.
- Each variable has an update rule. Both variables of the template add. A beam's `rotation` (built since November 30, 2026; [beams.md](beams.md)) composes through the exponential map, as FEBio's beam domain does.
- Constrained components stay in the system and are masked, as the fixture did.

### One block buffer, one pattern map

For a given mesh the tangent blocks have a fixed count and fixed (row, column) pairs. The system owns one device buffer, and every term writes its blocks into its own slice of it. Nothing is gathered on the host.

The sparsity is analysed once. `warp.sparse` builds a map from the block list to the matrix (`bsr_set_from_triplets` with `build_mapping`), and every later iteration only refills values through it (`bsr_set_from_mapped_values`). The product needed for prescribed displacements is taken straight from the blocks, so only one matrix is ever formed.

### A domain is a batch

`BrickDomain` is one element block with one material tree. Its three kernels have no branch on element or material type.

| Call | FEBio | Kernel launch | Writes |
| --- | --- | --- | --- |
| `update` | `Update` | elements x points | Cauchy stress, 6x6 tangent, spatial shape gradients, weight, status |
| `residual` | `InternalForces` | elements x nodes | The global residual, by atomic subtraction |
| `linearize` | `StiffnessMatrix` | elements x nodes x nodes | One 3x3 block per node pair |

FEBio throws on a negative Jacobian. A kernel cannot, so `update` writes a status code and the host reads the worst one.

### State apart from the model

`State` is the solution at one time. A step produces a new one and keeps the old until the new one converges, so a failed attempt has nothing to undo, and a converged state can be handed to the adjoint.

### What crosses to the host

| When | What |
| --- | --- |
| Per iterate | The worst status code and four norms |
| Per step | Target values of prescribed components, from the load curves |
| Per output state | Displacement and stress for the writers |

Run on a GPU since November 27 (section 8). Not yet done: nothing has been captured as a CUDA graph. `FemSolidDomain` evaluates the material in the force pass and again in the stiffness pass, and reads the Jacobians of all points on the host for its status check.

## 5. What is taken from Warp and Newton

Checked against Warp 1.19.0 as installed and Newton at `12bf1e6`.

| Piece | Used for | Status |
| --- | --- | --- |
| `warp.sparse` block matrices, triplet map | The global matrix, analysed once and refilled | In use |
| `warp.optim.linear` (CG, BiCGSTAB, GMRES, block preconditioners) | The linear solve | In use |
| `wp.Tape`, `Tape.record_func` | Reverse pass of the residual; the solve as one taped step | In use. Warp's `example_elastic_shape_optimization` handles a linear solve the same way |
| `warp.fem` geometry, spaces, quadrature, `integrate`, `interpolate` | Solid domains: tet4, and a second hex8 | In use (`FemSolidDomain`) |
| `warp.fem` boundary sides | Pressure on any facet type | Candidate; pressure is a hand-written kernel on quad4 today |
| `wp.HashGrid` | Contact search | Used by the contact draft |
| Newton `Model.state`, `SolverBase.step` conventions | The shape of the step | Followed in spirit (section 6) |
| Newton's solvers (Featherstone, MuJoCo, XPBD, VBD, Style3D, implicit MPM, semi-implicit, Kamino, Steel, coupled) | | Not used. They target rigid bodies, particles, cloth and granular material. We did not find a finite element solid or shell domain to reuse |
| Newton's Kamino factorizations (block-sparse LDL, blocked LLT with reordering, written in Warp) | A direct solve on the device for shell models | Candidate. They are built for per-world rigid-body systems; whether they suit a finite element matrix of this size is not known (section 8) |

### What the `warp.fem` domain showed

- **It reproduces the hand-written hex8.** Residual and tangent of `FemSolidDomain` and `BrickDomain` agree to 1e-12 at a random state, in double precision, with FEBio's node order and the material layer called inside the integrands.
- **tet4 came without writing an element.** The same class on `fem.Tetmesh` with a one-point rule matches FEBio on a six-element block to 2e-12.
- **It is differentiable as is.** The adjoint's reverse pass goes through `fem.integrate`, and the gradient check passes.
- **It does not cover shells.** `warp.fem` has no thick shell, so quad4 shells stay on the dedicated kernel. Question 13 of the materials draft asks the Warp team about this.
- **Speed is open.** The assembly note measured a dedicated kernel at about four times the `warp.fem` route on CPU. On a GPU only the small reference cases have been timed (section 8), which says little about speed.

So the earlier either-or between dedicated kernels and `warp.fem` becomes: `warp.fem` for solids to start, dedicated kernels where `warp.fem` has no element or measurements say it is needed, and each as a check on the other for hex8. As built since November 28: hex8 goes to the dedicated kernel by default, which also has the mass, and to `warp.fem` on request (`solids="warp.fem"`); tet4 went to `warp.fem` alone (decision R7) until December 2, 2026, and since then to the dedicated kernels by default as hex8 does, with `warp.fem` on request ([elements.md](elements.md), section 6). **Corrected November 30, 2026:** until then the internal force and the stiffness of every tet4 were 3/4 of FEBio's. The rule of order 0 that `warp.fem` (1.19) builds for a tetrahedron is the one-point Gauss rule of the cube collapsed onto it, a point at (1/2, 1/4, 1/8) with 3/4 of the volume as its weight, so it does not integrate a constant: a known bug of rules built with an explicit family ([NVIDIA/warp#2459](https://github.com/NVIDIA/warp/issues/2459)), corrected on Warp's main branch; 1.19 and 1.20 have it. The domain now gives FEBio's `FE_TET4G1` explicitly (the centroid, with the whole volume). The stored static case `tet4_block` could not show it: every loaded component there is prescribed, so displacements and stresses are the same whatever factor multiplies the internal force. It showed in the first dynamic tet4 case, `bk_tet4_mass_damping`, where the internal force stands against the inertia; `tests/test_run_path_fem.py` now holds the size of the internal force to a closed form. A question for the Warp team is in [open_questions.md](open_questions.md).

## 6. What Newton expects, and where this stands

From Newton's `SolverBase`, `State` and the experimental `CouplingInterface`.

| Newton | Here | Gap |
| --- | --- | --- |
| `Model.state()`; `solver.step(state_in, state_out, control, contacts, dt)`; states are double-buffered | `system.state()`; `solve_step(system, state, time)` returns a new State | The step takes an absolute time, for FEBio's load curves, not `dt`. A thin wrapper can give Newton's signature |
| External forces are inputs in `state_in.particle_f`; a solver reads them and never writes them | A `nodal_force` term exists since November 28 | A nodal-force term is the natural port: forces in, node positions out |
| Particles and bodies are the shared currency, in single precision | Nodes as entries, in double precision | Cast at the boundary. Question 3 of the model note asks the Newton team |
| `CouplingInterface`: effective mass at endpoints, forces harvested on proxies, notice of input state changes | None | Needs a mass matrix, so it follows dynamics |
| `notify_model_changed(flags)` | Parameters are device arrays changed in place | Map the flags when the wrapper is written |
| States can require gradients; a step can be taped | `solve_on_tape` | Compatible |

Nothing here is implemented against Newton. The point is that no choice made so far closes it off: the step is functional, state is separate, forces and parameters are device arrays.

## 7. Gradients

### Through equilibrium

A converged state satisfies R(u, p) = 0, and K = -dR/du is the tangent the Newton step already forms. For an output J(u):

    dJ/dp = lambda . dR/dp,        K^T lambda = dJ/du

```mermaid
flowchart LR
    up["Kernels upstream<br/><i>parameters from design variables</i>"] --> solve
    solve["<b>solve_on_tape</b><br/>forward: Newton, not recorded<br/>reverse: K^T lambda = dJ/du,<br/>then tape over update and residual"] --> down["Kernels downstream<br/><i>output from the solution</i>"]
    down --> loss["tape.backward(loss)"]
```

- **Cost.** One linear solve and one reverse pass, whatever the number of parameters. The Newton iterations are not recorded.
- **One implementation of each term.** The reverse pass runs the forward `update` and `residual` kernels under `wp.Tape`. Those are written for reverse mode; `linearize` is separate and never taped.
- **Parameters are device arrays.** Each term lists its own (`Term.parameters()`), as the material layer already provides. A term may also state which entries an array with one row per element acts on (`Term.parameter_entries`, optional; trusses and springs do): the forward sensitivities use it to difference the residual once for several parameters ([sensitivity.md](sensitivity.md), section 11, sensitivity.md F7).
- **Two ways in.** `parameter_gradient` takes dJ/du as an array. `solve_on_tape` registers the solve on a tape as one step, so kernels before and after it are differentiated by Warp as usual.

### The tangent the adjoint needs

FEBio's default pressure stiffness (`symmetric_stiffness = 1`) is a symmetrized form. On a facet with free edges it is not the derivative of the load vector. Newton only needs a direction, so that is acceptable there. The adjoint formula holds only for the true derivative.

So `linearize` takes an `exact` flag. Newton calls it as the input file asks. The adjoint calls it with `exact=True`. The same flag is where `tangent_scale` on the leaflet material is handled ([materials.md](materials.md), T14 as built).

Measured on the single-element pressure case:

| | FEBio's default form | Exact form |
| --- | --- | --- |
| Newton iterations over four load steps | 7, 9, 11, 13 (FEBio itself: 7, 9, 11, 13) | 3, 3, 3, 3 |
| Converged solution | Same to 1e-9 | Same to 1e-9 |
| Adjoint gradient of the top displacement with respect to Poisson's ratio | 0.0020 (wrong sign) | -0.0350 (matches the closed form) |

### Designed for here; state on November 28

Dynamics and contact are implemented since, as the table describes ([sensitivity.md](sensitivity.md)); the sensitivity to a nodal force is available through the nodal load term. Material history and the explicit term for outputs that read parameters are not.

| Case | How the same structure extends |
| --- | --- |
| Dynamics | Each step solves R_n(u_n; previous state, p) = 0. The reverse sweep visits the stored States backward, with one transpose solve per step and the tape giving the dependence on the previous state and on p. Step sizes chosen by the time step controller are treated as fixed |
| Material history | `commit` and `rollback` already separate trial from committed history, which is what a reverse sweep needs to revisit a step |
| Contact | Pairs are frozen at the converged state, as the contact draft does |
| Outputs that read stress or parameters directly | The explicit term dJ/dp is added to the adjoint term |
| Gradients with respect to prescribed displacements or nodal forces | The adjoint solution lambda is already the sensitivity to a nodal force |

## 8. The examples, and what was checked

| Function | File | Role |
| --- | --- | --- |
| `build_field_table(model)` | `discretization/fields.py` | Entries and boundary condition states |
| `select_domain(...)`, `select_load(...)` | `analysis/steps.py` | FEBio's choice of domain and load class |
| `build_system(model, device, solids, ...)` | `analysis/steps.py` | Coverage check, field table, term list. One argument per area with more than one form (`analysis/choices.py`) |
| `System.update`, `residual`, `tangent`, `constrained_matrix` | `assembly/system.py` | The passes of an iteration |
| `solve_step(system, state, time, ...)` | `solvers/nonlinear/newton.py` | One time step |
| `solve(A, b, method)` | `solvers/linear/warp_linear.py` | CG, BiCGSTAB, GMRES on the device; a sparse LU on the host (SciPy) and cuDSS on the device (the `gpu` extra); the default, `"auto"`, is cuDSS on a GPU where it is installed and the sparse LU otherwise. The dense host solve of the first draft was removed on December 1, 2026, and `factor` beside `solve` ([linear_solve.md](linear_solve.md)) |
| `run(system)` | `analysis/steps.py` | The step, with the time step controller; since November 29 the analysis steps of a model in sequence ([steps.md](steps.md)) |
| `parameter_gradient`, `solve_on_tape` | `sensitivity/adjoint.py` | Adjoint gradients |
| `check_parameter_gradients(system, output)` | `sensitivity/check.py` | Adjoint against finite differences for every parameter of every term |

`examples/run_path/basic_example.py` runs the path on `hex8_neo_hookean.feb`. `examples/run_path/gradient_check_case.py` runs the gradient check.

### Against FEBio

Warp 1.19.0, double precision. FEBio log data has 12 digits. The figures below are CPU runs. On November 27 every case was also run on a GPU (a workstation with two Quadro RTX 8000 (Warp 1.19.0, driver 580.82.07)): agreement with FEBio is the same, CPU and GPU results differ by about 1e-15 (3e-12 for CG on the shell patch), and step counts, Newton iterations and cutbacks are identical.

| Input | Elements | What it exercises | Largest relative difference |
| --- | --- | --- | --- |
| `hex8_neo_hookean.feb` | 1 hex8 | Prescribed displacement, free unknowns | 2e-12 |
| `quad4_shell_neo_hookean.feb` | 1 quad4 shell | Shell as displacement plus shell displacement | 2e-12 |
| `hex_block.feb` | 8 hex8 | Assembly; also run through `warp.fem` | 2e-12 |
| `shell_patch.feb` | 9 quad4 shells | Curved shell patch | 4e-12 |
| `hex8_pressure.feb` (new) | 1 hex8 | Follower pressure; also run through `warp.fem` | 3e-12, same iteration counts as FEBio |
| `tet4_block.feb` (new) | 6 tet4 | tet4 from `warp.fem` | 2e-12 |
| `two_material_pressure.feb` (new) | 8 hex8 in 2 domains, neo-Hookean and isotropic elastic | Several domains, pressure, reaction forces; both solid paths | 4e-12 displacement, 2e-12 stress, 7e-13 reactions; same iteration counts |
| `hex8_pressure_autostep.feb` (new) | 1 hex8 | Automatic time stepper, must points | Same ten step times and iteration counts |
| Shell patch under pressure, FEBio 4.9, from the pilot phase | 1,863 quad4 shells | Pressure on a real shell mesh, 17 output times | 8e-8 (single-precision plot file) |

The first four are also run with Warp's CG, BiCGSTAB and GMRES (4e-11), and give the same output times and iteration counts as the fixture.

### Checks made as a reviewer would

These were run to find what the first cases did not exercise. Four of them found errors, which are fixed.

| Check | Finding |
| --- | --- |
| Two materials in two domains | The dedicated domain matched FEBio. The `warp.fem` domain did not: `warp.fem` caches the kernels it generates by integrand name, so the second material reused the first material's kernels. Each material now gets integrands with their own names. |
| Reaction forces | FEBio's nodal `R` is minus the internal force at free and prescribed components and zero at fixed ones. It is not the residual at constrained components. `collect` now follows FEBio, and `StateResult` has `reaction_force`. |
| Automatic time stepper | FEBio passes the number of Newton iterations of the converged step to `AutoTimeStep`. The run path passed one fewer, as the fixture does, and took larger steps than FEBio. |
| Reformation limit | With full Newton FEBio allows `max_refs` iterations. The run path allowed one more, as the fixture does. With `max_refs` 8 on the stepper case FEBio fails 13 attempts and stops at t = 0.955516; the run path now converges the same ten steps, fails the same 13 attempts and stops at the same point. |
| FEBio's default BFGS (`max_ups` 10) against full Newton | Same solution to 2e-9 on the two-material case. Iteration counts differ with `nonlinear="newton"`, so step sequences under the automatic stepper can then differ from a FEBio run that uses BFGS; with the default, `nonlinear="input"`, FEBio's BFGS is followed. |

The time stepper and reformation limit findings apply to `analysis/static.py` in the model and I/O draft as well. On a displacement-driven single element with `opt_iter` 3, FEBio keeps the step at 0.1 for ten steps and the fixture grows it and finishes in six. The fixture was corrected in both places before the merge to `main` (decision R8).

### The gradient check case

`references/single_element/hex8_pressure.feb`: one unit hex8, neo-Hookean, symmetry conditions on three faces, follower pressure on the top face. The deformation is homogeneous uniaxial stress with Cauchy stress equal to minus the pressure, so there is a closed-form solution, and it depends on the modulus, Poisson's ratio and the pressure.

| Check | Result |
| --- | --- |
| Displacement and stress against the closed form, and with `linear = 1` | 1e-9 absolute |
| Exact pressure tangent against finite differences of the residual: hex8 face, shell front face, shell back face | 1e-8 relative |
| Adjoint gradient with respect to E, v and pressure, against the closed form | 2e-9 relative |
| The same through `warp.fem` | 2e-8 relative against central differences |
| The solve on a tape between two Warp kernels, gradient with respect to an upstream design variable | 1e-6 relative or better |

| Parameter | Value | Adjoint | Central difference |
| --- | --- | --- | --- |
| E | 1 | 0.178478623 | 0.178478623 |
| v | 0.3 | -0.034977172 | -0.034977172 |
| pressure | 0.2 | -0.892393115 | -0.892393116 |

`check_parameter_gradients` walks every parameter array that any term exposes, so a new term is covered by the same call.

### The linear solver on shells

On the 1,863-element shell patch, Warp's CG with the `diag` preconditioner took 470 to 990 iterations per solve. On a block matrix that preconditioner is scalar Jacobi; Warp's block-Jacobi and approximate inverse (`FSAI`) preconditioners were not tried ([linear_solve.md](linear_solve.md)). The comparison above used a sparse direct solve from SciPy on the host. A better preconditioner or a direct solver on the device is needed before shell models of this size are practical. Newton's Kamino solver has direct factorizations written in Warp (`kamino/_src/linalg/factorize`), which have not been tried here. cuDSS, NVIDIA's sparse direct solver for the GPU, was suggested in review and had not been tried when this was written (it is an optional solve since November 28, with measurements in the linear solve note); it can solve with the transpose from the same factors, which the adjoint of section 7 needs ([linear_solve.md](linear_solve.md), section 4).

### Tests and the FEBio build

The whole test suite on `main` after the merge: 149 tests in two tiers ([CONTRIBUTING](../../CONTRIBUTING.md), "Writing and running tests"). The full tier passes on CPU and on a GPU; two tests need VTK and skip without it. The first GPU run found one error: `FemSolidDomain` did not pass its device to `fem.integrate` and `fem.interpolate`, so a model built for CPU on a machine with a GPU failed. It is fixed.

FEBio for the new references is 4.13.0 built from source at `e4df3f8` without MKL, by `tools/build_febio.sh`. That build reproduces the stored results for `hex8_neo_hookean.feb`, made at `552138d`, exactly.

## 9. Points for review

Each was checked against the FEBio source (`e4df3f8`), Warp 1.19.0, Newton (`12bf1e6`) and the code of the combined drafts, which was merged to `main` on November 27.

**First, for both teams: how a new term enters the system.** Every new domain, load, interface or constraint is added today by editing `select_domain`, `select_load` or `build_system` (section 10). Whether a registry keyed by FEBio's type names would be the better structure, and whether a Warp or Newton convention applies, is stated once, as [decision P1 of the work plan](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system). It is open, and work continues the current way.

**For Steve and Jeff**

1. **Numbering by (node, variable).** FEBio numbers each free degree of freedom and removes constrained ones. Here every entry is a 3-vector and constrained components are masked. Does this lose anything FEBio relies on that we should plan for now, for example linear constraints or rigid bodies?
2. **One contract for domains, loads and contact.** FEBio keeps these as separate class families that the solver calls in turn. Is there a case where the order or the separation of those passes matters to the result?
3. **Residual sign.** The template uses FEBio's (external minus internal). The contact draft documents the opposite. The proposal is to change contact to FEBio's.
4. **Approximate tangents.** The symmetrized pressure stiffness and `tangent_scale` are two places where FEBio gives Newton a tangent that is not the derivative of the residual. Are there others in the features the valve and device models use?

**For the Warp team**

5. **Recording.** `solve_on_tape` must run its forward iterations without recording them. Warp 1.19 has no public way to pause a tape or to ask whether one is active, so it asks to be called outside the `with tape:` block. Is there a preferred way?
6. **A direct solver.** Thin shells need more than a block-diagonal preconditioner (section 8). Warp's `warp.optim.linear` is iterative only. Newton's Kamino solver has block-sparse LDL and blocked LLT factorizations in Warp. Are those meant to be usable outside Kamino for a matrix of 10^4 to 10^6 unknowns, or is another route recommended? Since this was written, cuDSS was suggested in review ([linear_solve.md](linear_solve.md), section 4).

## 10. Where the next features attach

The table is the plan as first written. Built since, each as its row says and described in its own note: `mass damping`, nodal forces, chordae, the contact potential, several steps and dynamic analysis. Also built since (the notes of each say when): penta6, tri3 and three-field domains, `pressure` on tri3 facets (December 1, 2026), beams, and rigid bodies the input moves.

| Feature | Attaches as | In |
| --- | --- | --- |
| penta6, tri3 domains; three-field domain | A branch of `select_domain` returning another `Term` | `analysis/steps.py`, `elements/` |
| `mass damping`; `pressure` on tri3 facets | A `Term` appended in `build_system`, as `pressure` is | `loads/` |
| Nodal forces (the port for Newton) | A `Term` whose parameter is the force array | `loads/` |
| Chordae (`Discrete`, nonlinear spring) | A `Term` on the uniaxial law of the material layer | `elements/` |
| Contact potential | The contact draft's interface as a `Term`, with its blocks in their own matrix | `contact/` |
| Several steps, per-step activation (built November 28; [steps.md](steps.md)) | A loop in `run`; `System.set_step` switches the mask, the acting terms and the time integration | `analysis/steps.py`, `assembly/system.py` |
| Dynamic analysis | Inertia from the domains through the same terms; generalized-alpha in the step | `analysis/`, `solvers/nonlinear/` |
| Beams, rigid bodies | New variables in the field table with their own update rule | `discretization/fields.py` |

### Augmentation: the hook of a term

Added December 2, 2026 (Handoff K; rigid_bodies.md R4, taken by MJ: one loop, built once, for every augmented term). The loop itself came with the prestrain constraints ([prestrain_constraints.md](prestrain_constraints.md), section 2); this makes a term part of it by one method.

FEBio (`FENewtonSolver::DoAugmentations`, called from `FESolidSolver2::Quasin` when the iteration of a time step has converged; `FESolver::Augment`), at `e4df3f8`:

1. Every active contact interface, nonlinear constraint and domain is asked to augment. All are asked, also after one has answered no.
2. The count of augmentations of the time step goes up, and the count of reformations returns to zero.
3. If one has not converged: the residual is computed anew at the same iterate, the strategy is told (`PreSolveUpdate`), and the stiffness is reformed only with `max_ups` 0 or `reform_augment`. The iteration goes on, with its count, its reference norms and the total increment of the time step as they are.

Here:

| What | Where |
| --- | --- |
| `Term.augment(state, naug) -> bool` | `assembly/system.py`. `state` is the converged iterate, with the term's data as its last `update` left it; `naug` the augmentations made before this one in the time step, from 0. True: the multipliers have converged. False: the term has replaced them, and the iteration goes on |
| Who is asked | Every term that acts in the analysis step and defines the method (`system.terms` holds the acting terms), and what the system lists that is not a term (`System.augmentations`: the prestrain constraints). A term in penalty form that defines the method answers True |
| What the term keeps | Its multipliers, as any history: those of the last converged time step, to which it returns in `begin_time_step` and `rollback` (which `run` calls after any failed attempt, section 3), taken in `commit`, and given to a restart by `restart_data` |
| The strategy | `Strategy.after_augmentation`, for Broyden's `PreSolveUpdate`; `reform_augment` is read from the solver record |
| Gradients | Nothing of the loop enters a gradient. A term with multipliers has history the State does not carry and sets `adjoint_ready` False |

That is the whole interface: a contact interface or a rigid connector with `laugon` defines `augment` and needs nothing else of the solver. Checked by a fixture term in `tests/test_augmentation_hook.py`, and against FEBio by the terms that use it.

## 11. Limits

- One analysis step as the template was first written (several since November 28; [steps.md](steps.md)). As first written: static analysis, hex8 and tet4 solids, quad4 shells, the materials the binding accepts, fixed and prescribed displacements, and pressure on quad4 facets given as one number with a load curve. Added since, each in its own note: dynamic steps with mass damping, trusses and springs, nodal loads, the contact potential.
- One small change outside the new files: `inspect` in `compiled.py` takes two optional functions through which a run path says which loads and element types it can build. The fixture's behavior is unchanged.
- No material history, so `commit` and `rollback` do nothing for materials.
- Checked on CPU and on a GPU. No timing beyond the small reference cases was taken.
- The first-iteration handling of prescribed displacements and the convergence tests were carried over from the fixture, which was compared with FEBio. The reformation limit and the iteration count given to the step controller were checked against the FEBio source and corrected (section 8); the rest was not re-derived.
- The line search settings `lstol`, `lsmin`, `lsiter` and `ls_check_jacobians` are applied since November 28 (FEBio's line search). `qn_method` and its settings, `reform_each_time_step`, `diverge_reform` and `max_residual` are followed by a run, built November 28 as the choice `nonlinear="input"` and the default since December 1, 2026 ([linear_solve.md](linear_solve.md), section 6); a run built with `nonlinear="newton"` is full Newton. A solver setting that is read but has no effect: the solver's `symmetric_stiffness` (FEBio uses it to choose matrix storage; here the matrix is always general). The coverage report lists each.
- The command line (`python -m febio_warp inspect` and `run`) goes through the run path since November 27, so it runs the pressure cases.
- There are two hex8 implementations (the dedicated brick domain and `warp.fem`). They agree to round-off on every case here. Keeping one is a decision for after the review.
- The FEBio references are from a source build without MKL, not an official release.

## 12. Decision points

Each row summarizes a point of section 9, where the full text is given. IDs follow the scheme of the design set (R for the run path). R1 to R3 are the contract every other area builds on; the [work plan](work_plan.md) calls them contract v0.

| ID | Decision | Options | Proposed | For | Detail |
| --- | --- | --- | --- | --- | --- |
| [P1](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system) | How a new term enters the system (a decision of the work plan, listed first here because it is about this path) | (a) Edit `select_domain`, `select_load` or `build_system` per term. (b) A registry keyed by FEBio's type names | Open. Work continues with (a) | Steve, Jeff, Warp team | Section 9, first point |
| R1 | How unknowns are numbered | (a) By (node, variable), each a 3-vector, with constrained components masked. (b) FEBio's equation numbers, with constrained ones removed | (a). 3x3 blocks throughout and a pattern that never changes | Steve, Jeff | Point 1 |
| R2 | One contract for domains, loads and contact | (a) One `Term` contract and a list. (b) Separate families called in turn, as FEBio | (a) | Steve, Jeff | Point 2 |
| R3 | Residual sign | (a) FEBio's, external minus internal, everywhere. (b) The sign the contact draft documents | (a) | Steve | Point 3 |
| R4 | Tangents Newton and the adjoint do not share | A term returns FEBio's tangent for Newton and the true derivative on request | Keep `linearize(exact=True)`. Known cases: symmetrized pressure, `tangent_scale`, and `mass damping`, with three more found since in contact and constraint terms ([sensitivity.md](sensitivity.md), section 4) | Steve, Jeff | Point 4 |
| R5 | Running the forward solve without recording it | Call the solve outside the tape block, or a supported way to pause a tape | Open | Warp team | Point 5 |
| R6 | A direct solver or stronger preconditioner for shells | Warp's `FSAI` and block Jacobi, a factorization on the device (cuDSS was suggested in review), or another route | Measure the preconditioners and try cuDSS ([linear_solve.md](linear_solve.md), decisions L1 and L2). cuDSS is an optional solve since November 28; the preconditioners were not studied. Still open | Warp team | Point 6 |
| R7 | Two hex8 implementations | (a) `warp.fem` for solids, dedicated kernels where it has no element. (b) Dedicated kernels throughout | (a) to start; both agree to round-off. As built since November 28, the dedicated kernel is the default for hex8, with `warp.fem` on request; for tet4 the same since December 2 ([elements.md](elements.md), decision E6). Still open | Steve, Warp team | Section 5 |
| R8 | The fixture of pull request 5 | It differs from FEBio in two places found here. Correct it there, or leave it since this path replaces it | Decided November 27: corrected in the fixture before the merge | Steve, MJ | Section 8 |

For gradients: R1, R2 and R4 are the ones the adjoint depends on. State apart from the model, one implementation of each term for the forward and reverse passes, and an exact tangent on request are what make a gradient cost one transpose solve.
