# Design notes

One note per development area. A note states the formulation, the FEBio source it follows, the
interfaces it adds to `src/febio_warp/`, and how the implementation will be verified. A note is
added or updated in the same pull request as the code it describes, or ahead of it for discussion.

Start with the [design overview](overview.md): one page on how the pieces fit, what state each is in, and what is only a first template. [deviations.md](deviations.md) lists where the code differs from FEBio, why, and how to get FEBio's behavior back.

What is open, and who is asked, is on one page that is kept current: [open questions and decisions](open_questions.md). The first open question for reviewers is how a new term enters the system: [decision P1 of the work plan](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system).

| Area | Note | Status |
|---|---|---|
| Materials | [materials.md](materials.md) ([decisions](materials.md#decision-points)), with [PR #2](https://github.com/JolleyLab/FEBio-Warp-Python/pull/2) | On `main`, under redesign |
| Prestrain constraints | [prestrain_constraints.md](prestrain_constraints.md) ([decisions](prestrain_constraints.md#6-decision-points)) | Built, December 2, 2026 |
| Contact | [contact.md](contact.md) ([decisions](contact.md#decision-points)), with [PR #1](https://github.com/JolleyLab/FEBio-Warp-Python/pull/1) | On `main`; sticky contact in its penalty form added November 29, release and `snap_tol` November 30 ([section](contact.md#sticky-contact-penalty-form)) |
| Assembly | [assembly.md](assembly.md) | Decided (full assembly); carried out in the run path template |
| Run path (unknowns, terms, Newton step, steps, pressure, warp.fem solids, gradients) | [run_path.md](run_path.md) ([decisions](run_path.md#12-decision-points)), with [PR #6](https://github.com/JolleyLab/FEBio-Warp-Python/pull/6) | Template on `main` |
| Verification | [verification.md](verification.md) ([decisions](verification.md#decision-points)) | On `main`: material points, single elements, small meshes, small problems, 31 suite problems, and the open mitral closure as an example. A runner that compares fields with a pinned FEBio build is not built |
| Central model, input and output | [model.md](model.md) ([decisions](model.md#9-decision-points)), with [PR #5](https://github.com/JolleyLab/FEBio-Warp-Python/pull/5) | On `main` |

[integration.md](integration.md) says how these drafts were made to fit together before they were merged to `main` on November 27, 2026, and what is left open.

## Areas after the first drafts

Each is a short note with a flow diagram, the FEBio source it follows, the approach, what was built and measured, the decision points for the team, and the FEBio test suite problems that verify it. Most have a first template on `main` since November 28, 2026; the first column says which. Start with [remaining_areas.md](remaining_areas.md), which says for each area what is built and what is still to do, orders the rest, and lists the decisions by reviewer. [valve_workflow.md](valve_workflow.md) reads the open valve inputs: what runs, and what a repair still needs. [work_plan.md](work_plan.md) is a draft that records the work packages and milestones of the first plan, with the state of each and what remains.

| Area | Note | Decision points | Needed by |
|---|---|---|---|
| Dynamics, mass damping (template code for a dynamic step series with mass damping; several steps are in their own note) | [dynamics.md](dynamics.md) | [D1 to D5](dynamics.md#7-decision-points) | Valve and device |
| Several analysis steps, with activation by step (template code: the steps of a model run in sequence with one system, a mask and acting terms per step; the suite's two-step problems take FEBio's time steps and iterations; a per-node displacement held across steps; gradients across a step boundary) | [steps.md](steps.md) | [ST1 to ST6](steps.md#7-decision-points) | Valve and device |
| Trusses and springs, with chordae as the first application (template code, static and dynamic; for chordae: tension-only and Ogden truss laws, rest lengths and anchors as parameters, the chord tension as an output and its gradients) | [trusses_and_springs.md](trusses_and_springs.md) | [C1 to C10](trusses_and_springs.md#7-decision-points), [C12 to C14](trusses_and_springs.md#13-trusses-for-chordae-what-is-next) | Valve |
| Ahead of FEBio: a register of what runs here and is not in FEBio, and how each addition is kept equivalent (kept current by a test) | [beyond_febio.md](beyond_febio.md) | [AH1, AH2](beyond_febio.md#4-decisions) | Everyone who adds a feature |
| Contact in the run (template code: FEBio's form and a smooth form, objectives for coaptation, a count of facet crossings; the open mitral input closes) | [contact_in_run.md](contact_in_run.md) | [K1 to K10](contact_in_run.md#7-decision-points) | Valve and device |
| Linear solve, nonlinear strategy, first GPU runs (FEBio's line search; a sparse solve on the host and cuDSS on the device, also with a pattern that only grows and reused factors; measurements). What a valve closure asks of cuDSS is in [cudss_needs.md](cudss_needs.md) | [linear_solve.md](linear_solve.md) | [L1 to L6](linear_solve.md#7-decision-points) | Valve and device |
| Output registry (template code: a registry of 19 plot variables read by the writers and the coverage report; FEBio's log data files) | [output.md](output.md) | [O1 to O4](output.md#5-decision-points) | Valve and device |
| Elements: order of work; three-field solid, penta6, tri3 shell | [elements.md](elements.md) | [E1 to E5](elements.md#7-decision-points) | Valve (order), device |
| Beams: FEBio's `linear-beam` on line2 and line3 (built, static and dynamic; a rotation variable, history at the integration points, a hook in the Newton loop) | [beams.md](beams.md) | [BM1 to BM3](beams.md#7-decision-points) | Device |
| Constraints: normal displacement (built November 30, with `relative` and a gradient to `scale`). Built: rigid bodies moved by the input, as geometry; the linear constraint set and the node distance as terms, with the augmentation loop (December 2); the `slide-line` constraint and fixed rigid bodies are in the shape enforcement note | [constraints.md](constraints.md) | [B1 to B4](constraints.md#5-decision-points) | Device |
| Superelastic nitinol (design only, December 2, 2026: what the applications need, the law, history at integration points, the adjoint of a path-dependent run for vessel, shape and nitinol parameters, a staged plan; no FEBio equivalent) | [nitinol.md](nitinol.md) | [NT1 to NT10](nitinol.md#9-decision-points) | Device |
| Rigid bodies as unknowns, joints under load, the rigid wall (design only, December 2: two entries per body in the field table, dependent entries eliminated at the level of the system, the rotation as a quaternion in the State; the mechanism linear constraints share) | [rigid_bodies.md](rigid_bodies.md) | [R1 to R9](rigid_bodies.md#10-decision-points) | Valve (the clip's last stage) and device |
| Sensitivity over steps: adjoints and automatic differentiation (template code: a reverse sweep over the steps of a dynamic run, also with self-contact; a forward sweep for many outputs and few parameters) | [sensitivity.md](sensitivity.md) | [S1 to S10](sensitivity.md#6-decision-points), [F1 to F7](sensitivity.md#11-forward-sensitivities), [G1 to G5](sensitivity.md#12-reach-and-coloring-as-a-shared-tool), [H1 to H3](sensitivity.md#13-a-fit-with-the-jacobian) | Gradients for both |
| Starting a run from a given state: FEBio's restart, and solving again after a parameter change (template code: `run(system, start=state)`, `equilibrate`, a state file) | [restart.md](restart.md) | [RS1 to RS9](restart.md#7-decision-points) | Fits, sweeps, a change to a closed valve |
| Shape enforcement (template code: `sliding-elastic` with tension against a fixed rigid target, the `slide-line` constraint, prescribed values per node from a map, strain and contact outputs; the public FINESSE inputs run and agree with FEBio) | [shape_enforcement.md](shape_enforcement.md) | [F1 to F7](shape_enforcement.md#6-decision-points) | Valve |
| The open valve inputs and what a repair needs: outputs, steps, rigid parts, sticky and tied contact; the published annuloplasties read against FEBio's constraint types. Built from it: the outputs, the steps, rigid parts moved by the input, and `sticky` in its penalty form; the open clip input is read by the coverage report | [valve_workflow.md](valve_workflow.md) | [W1 to W6](valve_workflow.md#8-decision-points) | Valve |

Notes describing the pilot phase are in [`pilots/docs/`](../../pilots/docs/).
