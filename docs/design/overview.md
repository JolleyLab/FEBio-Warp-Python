# FEBio-Warp design overview

Initial draft, November 26, 2026; results line brought up to date November 29. This page is the entry point to the design. It shows how the pieces fit, says what state each is in, and links to the note that holds the detail. It is a summary of first drafts, not a specification. Sections 1 to 4 describe pieces that have a design note and code, merged to `main` on November 27, 2026; their open questions are the decision points of each note. Each note opens with its own diagrams. Section 5 holds first templates for the areas after that; nothing in it is settled. Sections 4 to 6 were brought up to date on November 28, 2026, after the open mitral input first ran through closure.

**The rule the design follows.** Follow FEBio where it matters to a user or a reviewer: the same input files, the same names, the same formulations, the same outputs, and FEBio results as the reference. Build the internals for Warp: flat arrays on the device, one kernel per batch, a matrix pattern that is analysed once, state kept apart from the model, and gradients as a design requirement.

## 1. The whole path

```mermaid
flowchart TB
    feb([".feb, FEBio spec 4.0"]) --> model
    slicer["3D Slicer and SlicerHeart<br/>VTK mesh"] <--> model
    model["<b>Model</b><br/>host, FEBio names and IDs<br/><i>model and I/O</i>"]
    model --> cov["Coverage report<br/>runnable, or what is missing"]
    cov --> build["Build the system<br/>bindings read the model"]

    subgraph device["On the device"]
        fields["Unknowns<br/>(node, variable), 3-vectors"]
        mats["<b>Materials</b><br/>one kernel per<br/>material tree"]
        domains["Domains<br/>solid, shell, truss, spring<br/><i>beams later</i>"]
        loads["Loads<br/>pressure, nodal loads,<br/>body force, mass damping"]
        contact["<b>Contact</b><br/>points, pair search,<br/>potential; sliding-elastic<br/>to a fixed target"]
        matrix["Block matrix<br/>structural pattern analysed once;<br/>contact tangent in a matrix of its own"]
    end

    build --> fields
    build --> mats
    fields --> domains & loads & contact
    mats --> domains
    domains & loads & contact --> matrix

    matrix --> run["<b>Run path</b><br/>static and dynamic steps in sequence,<br/>time stepper, Newton or quasi-Newton<br/>with line search, linear solve"]
    run --> state["State<br/>one per converged time"]
    state --> results(["Results<br/>.xplt for FEBio Studio,<br/>FEBio log data files,<br/>VTKHDF for Slicer and ParaView"])
    state -.-> grad["Gradients<br/>adjoint through equilibrium<br/>and over dynamic steps, wp.Tape"]
    febio["FEBio run of the same input<br/><i>verification</i>"] -.->|compared with| results
```

## 2. The pieces

| Piece | What it is | State | Note | Code |
| --- | --- | --- | --- | --- |
| Model and I/O | One `Model` object holding what a FEBio input defines. Reads and writes `.feb`, writes `.xplt`, FEBio's log data files and VTKHDF, exchanges meshes with 3D Slicer. A coverage report says whether an input can run and lists what is missing. | On `main` | [model.md](model.md) | [PR #5](https://github.com/JolleyLab/FEBio-Warp-Python/pull/5) |
| Materials | FEBio's material structure (typed parameters with ranges, axes and fibers, mixtures, the uncoupled split, history), composed in Python so that Warp compiles each material tree into one kernel. | On `main` | [materials.md](materials.md) | [PR #2](https://github.com/JolleyLab/FEBio-Warp-Python/pull/2) |
| Contact | Point-based contact potential after Kamensky et al. and FEBio's `FEContactPotential`: contact points, pair search on the device, force and tangent, gradients. | On `main` | [contact.md](contact.md) | [PR #1](https://github.com/JolleyLab/FEBio-Warp-Python/pull/1) |
| Verification | FEBio-Warp run on FEBio inputs and compared with pinned FEBio results, at four levels: material point, element, small problem, application. | On `main` | [verification.md](verification.md) | [PR #4](https://github.com/JolleyLab/FEBio-Warp-Python/pull/4) |
| Integration | The four drafts made consistent where they meet, before the merge to `main`. | Merged | [integration.md](integration.md) | `main` |
| Run path | From a model to a result: unknowns, terms, the Newton step, the step driver, pressure, solids on `warp.fem`, adjoint gradients. | Template on `main` | [run_path.md](run_path.md) | [PR #6](https://github.com/JolleyLab/FEBio-Warp-Python/pull/6) |

## 3. One run

```mermaid
flowchart TB
    start(["Model"]) --> system["build_system<br/>field table and terms"]
    system --> step["Step driver<br/>analysis steps and what acts in each,<br/>load curves, time stepper, must points"]
    step --> update["Update<br/>each domain evaluates its material once per point"]
    update --> status{"Any failed point ?<br/>negative Jacobian, non-finite"}
    status -- yes --> cut["Reject, cut the step back"] --> step
    status -- no --> assemble["Residual and tangent<br/>every term writes its slice of one buffer"]
    assemble --> mask["Mask constrained components"]
    mask --> solve["Linear solve<br/>on the device, or sparse LU on the host;<br/>with a quasi-Newton strategy, old factors and update pairs"]
    solve --> ls["Line search<br/>FEBio's rule"]
    ls --> conv{"Converged ?<br/>dtol, etol, rtol"}
    conv -- no, within max_refs --> update
    conv -- no, limit reached --> cut
    conv -- yes --> commit["Commit history, store the State"]
    commit --> more{"End time ?"}
    more -- no --> step
    more -- yes --> out(["Results"])
    commit -.-> adj["Adjoint at each converged State<br/>transpose of the same tangent;<br/>a reverse sweep over the steps"]
```

## 4. Where it follows FEBio and where it differs

| Topic | Same as FEBio | Different, and why |
| --- | --- | --- |
| Input and output | `.feb` in, `.xplt` out, FEBio names for parameters and plot variables | A host `Model` that can also be built in code or from Slicer |
| Unknowns | Variable names; free, fixed and prescribed states | Numbered by (node, variable) with 3x3 blocks; constrained components masked, not removed, so the matrix pattern never changes |
| Domains and loads | What each computes, integration rules, node order, sign of the residual (external minus internal) | One contract for domains, loads and contact; flat point data; one kernel set per material tree |
| Materials | Parameters, ranges, axes, mixtures, formulas checked against FEBio source and runs | Composition happens before compilation; failure is a status code per point, since a kernel cannot throw |
| Contact potential | The law, its parameters, the default integration points, the exclusion of neighboring elements | In a run the default is a smooth form of the law (no normal test, exclusion by reference distance, reference weights), with FEBio's form one argument away. In FEBio's form, gates applied per point pair. An optional radius offset per point; the contact tangent in a matrix of its own. Listed in the contact notes and in [deviations.md](deviations.md) |
| Nonlinear solve | Prescribed displacements, convergence norms, `max_refs`, the time stepper and its retries; in a dynamic step, FEBio's time integration and initial accelerations | The strategy the input asks for, as FEBio runs it (BFGS, Broyden, full or modified Newton), with FEBio's line search; full Newton whatever the input asks with `nonlinear="newton"`. The mass damping stiffness is the derivative of its force by default, with FEBio's form as a setting |
| State | What a converged step holds | A step maps one State to the next and does not modify the model, so a run can be differentiated |
| Gradients | None in FEBio | Adjoint through equilibrium using the transpose of the tangent, a reverse sweep over the steps of a dynamic run, and `wp.Tape` for the residual. An exact tangent is available where FEBio's is approximate (symmetrized pressure stiffness) |

## 5. First templates: nothing here is settled

These areas have a first shape in the run path template, or only a placeholder. Each has a short design note with a flow diagram, a proposed approach, what has been explored and the decision points for the team. Since November 28 most have first template code on `main` (trusses and springs, nodal loads, dynamic steps with mass damping, FEBio's line search, two direct linear solves, the contact potential in a run, gradients over the steps of a run, and the terms of shape enforcement); the table below is updated for those, and [deviations.md](deviations.md) lists where that code differs from FEBio. [remaining_areas.md](remaining_areas.md) orders them along the path to the first application runs.

| Area | First template | Not yet | Design note |
| --- | --- | --- | --- |
| Elements | hex8, tet4 and quad4 shell on dedicated kernels (the default for the solids, tet4 since December 2, 2026); hex8 and tet4 on `warp.fem` on request; two-node trusses and springs for chordae; mass for hex8, tet4, quad4 shell and truss | the three-field element, penta6 and tri3 shell (device path) | [trusses_and_springs.md](trusses_and_springs.md), [elements.md](elements.md) |
| Loads | Follower pressure on quad4 and tri3 facets; nodal loads; `mass damping` and a constant body force, on the whole of every part its element set or part list touches, as FEBio; load curves on mass damping `C` and contact `kc` | A body force that varies in space; a pressure given as a map over the surface | [dynamics.md](dynamics.md) for `mass damping` |
| Constraints | Fixed and prescribed displacements by masking, with one value per node from a NodeData map; the `slide-line` constraint between two edges; the `linear constraint` boundary condition, by elimination; the `linear constraint` set and `node distance`, with augmentation; a rigid body fixed in all six components, read as geometry; `normal displacement` | Rigid bodies that move and joints; general math expressions for prescribed values | [constraints.md](constraints.md), [shape_enforcement.md](shape_enforcement.md) |
| Linear solve | Warp's CG, BiCGSTAB and GMRES with a Jacobi preconditioner; a sparse LU on the host; cuDSS on the device (the `gpu` extra, and the default there), which took a shell patch from 20 s to 2 s, also with a pattern that only grows and factors reused across solves; FEBio's quasi-Newton strategies (BFGS, Broyden) on the factors of an earlier tangent, as an option | A stronger preconditioner for large solids; the transpose solve from cuDSS factors for the adjoint | [linear_solve.md](linear_solve.md) |
| Steps | Static and dynamic steps with FEBio's time stepper, alpha_f below 1 included; several steps in sequence with activation by step, a static step after a dynamic one included | Gradients through a static step after a dynamic one | [dynamics.md](dynamics.md), [steps.md](steps.md) |
| Contact in the run | The contact potential as a term, with points from the model's surfaces, pairs found at every iterate and its tangent in a matrix of its own; small cases and suite `co62` agree with FEBio, and the open mitral input closes end to end with FEBio's line search | FEBio's element-pair `w_tol`; gradients with respect to the radii and the exponent of the potential (`kc` has one); a measure with a gradient before contact starts. Built since: a smooth tier (the default), contact in the adjoint, smooth measures of coaptation, a count of facet crossings | [contact_in_run.md](contact_in_run.md) |
| Shape enforcement | FEBio's `sliding-elastic` interface with tension against a fixed rigid target, with the exact non-symmetric tangent and its penalty on a load curve; the three public FINESSE inputs run end to end and agree with FEBio, 3 to 5 times faster on one GPU than FEBio with Pardiso on 8 threads | Friction, two passes, augmented Lagrangian; a target that moves; the steps that fail late in the ramp on the largest input | [shape_enforcement.md](shape_enforcement.md) |
| Sensitivity | Parameter gradients through one equilibrium solve, and through the steps of a dynamic run by a reverse sweep, also with self-contact (pairs held as found); the solve as one step on a tape; chord tension, chord force on a node set and smooth contact measures as objectives; the sweep also crosses the boundary between analysis steps | Material history, the radii and the exponent of the contact potential, the mass, shape gradients | [sensitivity.md](sensitivity.md) |
| Output | A registry of FEBio's plot variables, read by the plot file writer, the VTKHDF writer and the coverage report: displacement, stress, reaction forces, relative volume, Lagrange strain (hex8 and quad4 shell parts), shell thickness, contact gap, pressure and area (contact potential and sliding-elastic), the spring variables, truss stretch, right stretch, nodal velocity, surface reaction force. FEBio's log data (`node_data`, `element_data`, `face_data`, `surface_data`) with FEBio's file names and number format. Kept in the results and not written, since FEBio has no name for them: the axial force of a truss, pairs, energy, intersecting facet pairs | Decisions O1 to O4; results streamed to the writer; Lagrange strain of tet4 parts; names that need a new value (accelerations, strain energy density, contact traction); a file opened in FEBio Studio | [output.md](output.md) |
| Newton (the physics library) | The step is functional and state is separate, as Newton's solvers expect | A wrapper with Newton's `step` signature; nodal forces in, positions out | [run_path.md](run_path.md), section 6 |
| Performance | Double precision, checked for correctness on CPU and on a GPU; whole-run timings on a GPU, including the closure of the open mitral input (about 70 s with cuDSS in the smooth contact form) | Assembly and solve timed apart at larger sizes; single precision where it is adequate | [linear_solve.md](linear_solve.md), section 6 |

Design shells, kept in view so that nothing built now closes them off: a superelastic nitinol law (design note: [nitinol.md](nitinol.md); for beams and solids; FEBio's elastic beam is built since November 30, 2026: [beams.md](beams.md)), rigid bodies that move and joints, sliding contact with friction and sticky contact.

## 6. Targets and checks

| Application | Open FEBio input | What it adds beyond the shared core |
| --- | --- | --- |
| Atrioventricular valve closure | `P2Prolapse_Mitral.feb` (FEBio model repository, file 3572) | Chordae springs, leaflet self-contact |
| Transcatheter pulmonary valve replacement | Six deployments (files 3598 to 3603), for example `RVOT1_TPV25.feb` | Two steps, tet4 device, penta6 vessel with uncoupled HGO, tri3 shell tubes, three contact pairs |
| Patch and verification problems | Small inputs in `references/` | One feature each |

The shared core both applications need: dynamic analysis, mass damping and the contact potential. Pressure is a valve load; TPVR file 3599 has none ([remaining_areas.md](remaining_areas.md), section 1).

Checks so far compare with FEBio on the same input, in double precision, on CPU and on a GPU: material points, single elements, small meshes, pressure, two materials in two domains, reaction forces, and the automatic time stepper. Figures are in the notes linked above. One application input runs end to end, the closure of the open mitral input, and is compared with FEBio's stored results ([contact_in_run.md](contact_in_run.md)); the three public FINESSE inputs also run end to end and are compared with FEBio runs ([shape_enforcement.md](shape_enforcement.md)); what the other open valve input needs is in [valve_workflow.md](valve_workflow.md).

## 7. Reading order

1. This page.
2. [integration.md](integration.md): how the four drafts meet.
3. [model.md](model.md), then [materials.md](materials.md) and [contact.md](contact.md).
4. [run_path.md](run_path.md): the path through all of them on small cases.
5. [verification.md](verification.md): how results are compared with FEBio.
6. [remaining_areas.md](remaining_areas.md): the path to the application inputs as planned on November 26, with one short note per area; and [valve_workflow.md](valve_workflow.md): what the open valve inputs need today.
