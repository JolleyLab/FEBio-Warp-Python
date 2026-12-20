# FEBio-Warp design overview

Initial draft, November 26, 2026; state brought up to date December 3, 2026. This page is the entry point to the design. It shows how the pieces fit, says what state each is in, and links to the note that holds the detail. It is a summary of first implementations, not a specification: nothing here is settled, and the open questions are the decision points of each note, indexed in [open_questions.md](open_questions.md). Each note opens with its own diagrams. Sections 1 to 4 describe the structure, on `main` since November 27, 2026. Section 5 lists what is built and what is not, by area.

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
        domains["Domains<br/>solid, shell, truss,<br/>spring, beam"]
        loads["Loads and constraints<br/>pressure, nodal loads,<br/>body force, mass damping,<br/>constraints, rigid bodies"]
        contact["<b>Contact</b><br/>potential (points, pair search);<br/>sliding-elastic, sticky, tied"]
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
    state -.-> grad["Gradients<br/>adjoint through equilibrium,<br/>over dynamic steps and<br/>through material history, wp.Tape"]
    febio["FEBio run of the same input<br/><i>verification</i>"] -.->|compared with| results
```

## 2. The pieces

| Piece | What it is | Note | Code |
| --- | --- | --- | --- |
| Model and I/O | One `Model` object holding what a FEBio input defines. Reads and writes `.feb` and `.xplt`, writes FEBio's log data files and VTKHDF, exchanges meshes with 3D Slicer. A coverage report says whether an input can run and lists what is missing. | [model.md](model.md), [output.md](output.md) | [`model/`](../../src/febio_warp/model), [`io/`](../../src/febio_warp/io), [`output/`](../../src/febio_warp/output) |
| Materials | FEBio's material structure (typed parameters with ranges, axes and fibers, mixtures, the uncoupled split, history), composed in Python so that Warp compiles each material tree into one kernel. | [materials.md](materials.md) | [`materials/`](../../src/febio_warp/materials) |
| Contact | Point-based contact potential after Kamensky et al. and FEBio's `FEContactPotential`; FEBio's `sliding-elastic`, `sticky` and tied interfaces in their penalty forms, `sticky` also by augmented Lagrangian. | [contact.md](contact.md), [contact_in_run.md](contact_in_run.md) | [`contact/`](../../src/febio_warp/contact) |
| Run path | From a model to a result: unknowns, terms, the Newton step, the step driver, adjoint gradients. | [run_path.md](run_path.md) | [`assembly/`](../../src/febio_warp/assembly), [`analysis/`](../../src/febio_warp/analysis), [`solvers/`](../../src/febio_warp/solvers), [`sensitivity/`](../../src/febio_warp/sensitivity) |
| Verification | FEBio-Warp run on FEBio inputs and compared with pinned FEBio results, at four levels: material point, element, small problem, application. | [verification.md](verification.md) | [`tests/`](../../tests), [`references/`](../../references) |

All are on `main`.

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
| Contact potential | The law, its parameters, the default integration points, the exclusion of neighboring elements. FEBio's form is what a `contact potential` runs | A smooth form of the law (no normal test, exclusion by reference distance, reference weights) has a name of its own, `smooth contact potential`, and is part of the preset of this code (`--preset febio_warp`). In FEBio's form, gates applied per point pair. An optional radius offset per point; the contact tangent in a matrix of its own. Listed in the contact notes and in [deviations.md](deviations.md) |
| Nonlinear solve | Prescribed displacements, convergence norms, `max_refs`, the time stepper and its retries; in a dynamic step, FEBio's time integration and initial accelerations; the strategy the input asks for, as FEBio runs it (BFGS, Broyden, full or modified Newton), with FEBio's line search | Full Newton whatever the input asks with `nonlinear="newton"`. The mass damping stiffness is FEBio develop's by default (`damping_tangent="febio"`); the derivative of its force (`"exact"`, in the preset of this code) and the form of FEBio 4.13.0 are settings ([dynamics.md](dynamics.md), D4) |
| State | What a converged step holds | A step maps one State to the next and does not modify the model, so a run can be differentiated |
| Gradients | None in FEBio | Adjoint through equilibrium using the transpose of the tangent, a reverse sweep over the steps of a dynamic run, also through material history, forward sensitivities, and `wp.Tape` for the residual. An exact tangent is available where FEBio's is approximate (symmetrized pressure stiffness) |

### P1. How a new term enters the system

Open; asked of Steve, Jeff and the Warp team ([open_questions.md](open_questions.md), sections 3 and 4). Every domain, load, interface or constraint enters a run through shared functions: `select_domain`, `select_load` and `build_system` in `analysis/steps.py`, with a branch per kind, and the coverage functions beside them. FEBio instead registers each class under its type string (`REGISTER_FECORE_CLASS`) and creates it through a factory. The options: (a) a new term adds its own branch to the shared functions; (b) a registry keyed by FEBio's type names, where each term registers its builder, either as each module adds itself or as one list per package in FEBio's manner. The code does (a) today; a move to (b) would be one migration, and what it would touch is in [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch).

## 5. What is built, by area: nothing here is settled

Every area below has a first implementation on `main`, compared with FEBio where FEBio has a counterpart. Each has a design note with a flow diagram, the approach, what was measured and the decision points for the team. The [README table](../../README.md#design-and-status) has the full lists by FEBio name, [deviations.md](deviations.md) lists where the code differs from FEBio, and [open_questions.md](open_questions.md) lists what is open and who is asked.

| Area | Built | Not yet | Design note |
| --- | --- | --- | --- |
| Elements | hex8, penta6 and tet4 solids on dedicated kernels (hex8 and tet4 also on `warp.fem`, as a cross-check); the three-field solid and shell, penalty or augmented Lagrangian; quad4 and tri3 shells; trusses and springs; FEBio's beam and a two-node beam with gradients | FEBio's EAS and ANS shells; the three-field shell in a dynamic step | [elements.md](elements.md), [trusses_and_springs.md](trusses_and_springs.md), [beams.md](beams.md) |
| Loads | Follower pressure on quad4 and tri3 facets; nodal loads; mass damping; a constant body force; load curves, also on mass damping `C` and contact `kc` | A body force that varies in space | [dynamics.md](dynamics.md) |
| Constraints | Fixed and prescribed displacements, also per node from a map; `normal displacement`; `prescribed deformation`; `slide-line`; the `linear constraint` boundary condition; the `linear constraint` set and `node distance`, with augmentation; the rigid wall | Lagrange multipliers as unknowns | [constraints.md](constraints.md), [shape_enforcement.md](shape_enforcement.md) |
| Rigid bodies | Bodies fixed or moved by the input, as geometry; bodies with open components solved for as FEBio does, static and dynamic, with their loads | Connectors other than the lock and revolute joint | [rigid_bodies.md](rigid_bodies.md) |
| Linear solve | Warp's CG, BiCGSTAB and GMRES; a sparse LU on the host; cuDSS on the device (the `gpu` extra, and the default there), also with a pattern that only grows and factors reused across solves | A preconditioner for shells | [linear_solve.md](linear_solve.md) |
| Steps | Static and dynamic steps with FEBio's time stepper, for every alpha_f; several steps in sequence with activation by step; a restart from a state | Gradients through a static step after a dynamic one | [dynamics.md](dynamics.md), [steps.md](steps.md), [restart.md](restart.md) |
| Contact in the run | The contact potential as a term, in FEBio's form and a smooth form; `sliding-elastic`, `sticky`, `tied-node-on-facet` and `tied-elastic` in their penalty forms, `sticky` also by augmented Lagrangian; smooth measures of coaptation; a count of facet crossings | Augmented Lagrangian forms but sticky's; a step cut on a crossing | [contact.md](contact.md), [contact_in_run.md](contact_in_run.md) |
| Shape enforcement | `sliding-elastic` with tension against a fixed rigid target; the three public FINESSE inputs run end to end and agree with FEBio | A target that moves; the steps that fail late in the ramp on the largest input | [shape_enforcement.md](shape_enforcement.md) |
| Sensitivity | Parameter gradients through one equilibrium solve and through the steps of a dynamic run, also with self-contact, across step boundaries, through material history and through tied and sticky anchors; forward sensitivities; fits with the Jacobian | The radii and the exponent of the contact potential, the mass, shape gradients of solids; systems with rigid bodies that have unknowns | [sensitivity.md](sensitivity.md) |
| Output | A registry of FEBio's plot variables, read by the plot file writer, the VTKHDF writer and the coverage report; FEBio's log data with FEBio's file names and number format | Results streamed to the writer; names that need a new value (strain energy density, contact traction) | [output.md](output.md) |
| Newton (the physics library) | The step is functional and state is separate, as Newton's solvers expect | A wrapper with Newton's `step` signature; nodal forces in, positions out | [run_path.md](run_path.md), section 6 |
| Performance | Double precision, checked for correctness on CPU and on a GPU; whole-run timings on a GPU, including the closure of the open mitral input | Assembly and solve timed apart at larger sizes; single precision where it is adequate | [linear_solve.md](linear_solve.md), section 6 |

Kept in view so that nothing built now closes them off: the three-dimensional superelastic nitinol law on solids (the uniaxial law runs on trusses and beams: [nitinol.md](nitinol.md)), rigid connectors under load, and friction of a wire on a surface ([beams.md](beams.md), section 13).

## 6. Targets and checks

| Application | Open FEBio input | What it adds beyond the shared core |
| --- | --- | --- |
| Atrioventricular valve closure | `P2Prolapse_Mitral.feb` (FEBio model repository, file 3572) | Chordae springs, leaflet self-contact |
| Transcatheter pulmonary valve replacement | Six deployments of project 136 (files 3598 to 3603), for example `RVOT1_TPV25.feb` | Two steps, tet4 device, penta6 vessel with uncoupled HGO, tri3 shell tubes, three contact pairs |
| Patch and verification problems | Small inputs in `references/` | One feature each |

The shared core both applications need: dynamic analysis, mass damping and the contact potential. Pressure is a valve load; project 136, file 3599 (`RVOT1_TPV25.feb`) has none.

Checks so far compare with FEBio on the same input, in double precision, on CPU and on a GPU: material points, single elements, small meshes, pressure, two materials in two domains, reaction forces, and the automatic time stepper. Figures are in the notes linked above. Two application inputs run end to end: the closure of the open mitral input, compared with FEBio's stored results ([contact_in_run.md](contact_in_run.md)), and `Parametric_Mitral.feb` of project 153, with truss chordae, compared with a FEBio run at its last state (`tests/test_model_repository.py`); the three public FINESSE inputs also run end to end and are compared with FEBio runs ([shape_enforcement.md](shape_enforcement.md)); what the other open valve input needs is in [valve_workflow.md](valve_workflow.md).

## 7. Reading order

1. This page.
2. [model.md](model.md), then [materials.md](materials.md) and [contact.md](contact.md).
3. [run_path.md](run_path.md): the path through all of them on small cases.
4. [verification.md](verification.md): how results are compared with FEBio.
5. [valve_workflow.md](valve_workflow.md): what the open valve inputs need today.
