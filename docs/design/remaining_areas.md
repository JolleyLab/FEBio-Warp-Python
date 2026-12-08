# Remaining areas: the path to the first application runs

Template for discussion, November 28 and 29, 2026 (v0.3). For Steve Maas, Jeff Weiss, Ryan Black and the Warp team. Nothing here is settled.

**What changed from v0.2.** That version, of November 26, was design only: a map of eight areas with no code. Since then first templates of most of them are on `main` (dynamics and mass damping, trusses and springs, nodal loads, the linear solve, FEBio's line search, contact in a run, sensitivity over steps), and the open mitral input runs through closure and agrees with FEBio. This version says, area by area, what is built and what still stands between the code and the applications. Section 5 is as it was.

**December 6, 2026.** Built for the TPVR device work: gradients through relative conditions declared in a later step; load curves on a beam's section constants, a release factor and a round wire with gradients on the `invariant-beam`; a static step after a dynamic one for beams (its gradients checked on a truss case); mass damping on a beam part (FEBio stops on it, so this one has no FEBio reference); the three-field solid's augmented Lagrangian; `seg_up` above 0 on the edge contact; and friction on the edge contact (`fric_coeff`, FEBio-Warp only). Each of the others against FEBio ([beams.md](beams.md), [elements.md](elements.md), [contact.md](contact.md), [deviations.md](deviations.md) row 14m).

**Status, December 3, 2026.** Brought up to date with `main`. Built since v0.3: the device elements, beams, constraints, rigid bodies with open components, tied contact and sliding contact with friction, every alpha_f, material history and its gradients. The diagram of section 2 and the tables of sections 3, 4 and 7 say so where they changed. Since December 6, 2026 the three project 152 inputs run to the end as published, on one P100 each, and FEBio's run of the baseline (MKL Pardiso) and ours are 1e-2 of the frame's largest displacement apart at the end of the crimp, for a cause not proven. Also since December 6 a small generated deployment with every setting of the project 152 inputs, `tv_small_deploy`, runs with the defaults and agrees with FEBio: the same iterations in every time step on the CPU, the frame and vessel within 1e-6 at the end; on a P100 the frame's positions at t = 2 differ from FEBio's by 5.5e-4, for a cause not yet known (`tests/test_tpvr_small_deploy.py`). The current lists by area are in the [README table](../../README.md#design-and-status).

**What this is.** A map of what stands between today's code and the applications, with one short note per area. Each note has a flow diagram, the FEBio source it follows, what Warp already provides, the approach, what was built and measured, the decision points for the team, and the FEBio test suite problems that verify it.

**What is asked of a reader.** The notes are meant to help plan the architecture: where a proposal is wrong, which option to take at each decision point, and what is missing. Section 5 lists the decisions by who is best placed to make them. [work_plan.md](work_plan.md) holds the work packages, and [valve_workflow.md](valve_workflow.md) the detail for the open valve inputs and for a repair.

**Assumptions.** The model and reader, and the run path (field table, terms, Newton step, step driver, adjoint), are on `main` since November 27, 2026 and are the structure everything attaches to; the run path's decision points are still open. If review changes either, the notes change with it; section 8 says which.

**The rule followed.** FEBio decides inputs, formulations, defaults and outputs, and is the reference for every result. The internals are built for Warp: flat device arrays, one kernel per batch, a matrix pattern analysed once, state apart from the model, and gradients as a requirement. Gradients of a solution are the one place with no FEBio design to follow (section 6).

## 1. What the targets ask for

The guide is how these simulations have been set up in FEBio in the published work, and the inputs are the ones published with it in the FEBio model repository user projects.

| Work | Setup in FEBio | Open input |
| --- | --- | --- |
| Wu et al. 2022 (J Biomech Eng), Wu et al. 2023 (J Mech Behav Biomed Mater) | quad4 shell leaflets, isotropic Lee-Sacks; chordae as tension-only two-node springs with a displacement threshold; potential-based contact; pressure ramp over 0.005 s; implicit dynamics with mass damping to reach the quasi-static state; automatic time stepping; tolerances 0.001 and 0.01 | |
| Aslan et al. (arXiv 2509.22865) | The same valve setup with contact potential `kc` 2, `p` 4, `R_in` 0.2, `R_out` 0.5, `w_tol` 0.6; generalized-alpha with mass damping on the leaflets; clip steps with sticky contact | Project 134: `P2Prolapse_Mitral.feb` (file 3572), `Dilation_Mitral.feb` (file 3571) |
| Mangine, Laurence et al. (arXiv 2411.09599) | The same leaflet setup; chordae as branched networks of `linear truss` elements; mass damping on leaflets and chords | |
| Zelonis et al. (arXiv 2507.06337) | Device as an isotropic elastic solid with a step load curve on its modulus; vessel as uncoupled Holzapfel-Gasser-Ogden with local axes; potential-based contact that changes by step; `normal displacement` on crimping tubes; mass damping on the device; full Newton | Project 136: six deployments (files 3598 to 3603) |
| Maheshwari, Wu et al. (arXiv 2601.05410) | Material sensitivity study on the TPVR setup. Not re-read for this note | |

The table below compares three of these. The first column is the open mitral input (file 3572). The second is current practice for chordae, from Mangine, Laurence et al. The third is open file 3599, one of the six TPVR deployments. All were read on November 26, 2026.

| | Open mitral input | Current valve practice | TPVR deployment (file 3599) |
| --- | --- | --- | --- |
| Leaflets or tissue | 7,200 quad4 `elastic-shell`, nodal normals, thickness per element | quad4 shells, thickness 0.396 mm | hex8 and penta6 vessel; two tri3 shell tubes |
| Material | `isotropic Lee-Sacks` with `tangent_scale` 10 | Isotropic Lee-Sacks | Uncoupled `Holzapfel-Gasser-Ogden` with per-element `mat_axis`; `isotropic elastic` with `E` on a load curve; `neo-Hookean` |
| Chordae or device | 100 `nonlinear spring` elements in 8 sets | Branched networks of `linear truss` elements, E 150 MPa, area 1.0 or 0.44 mm^2 | tet4 device |
| Analysis | 1 dynamic step, 200 steps of 1e-4, `rhoi` 0 | Dynamic, generalized-alpha, largest step 1e-4 s | 2 dynamic steps, `rhoi` 0 |
| Nonlinear solve | BFGS (`max_ups` 10), `lstol` 0.9, symmetric | Not stated | Full Newton (Broyden with `max_ups` 0), `lstol` 0.9, non-symmetric |
| Boundary conditions | `zero displacement`, `zero shell displacement` | Annulus and papillary tips fixed | `zero displacement`, `normal displacement` on two surfaces |
| Loads | `pressure` on a load curve, `mass damping` on leaflets | Pressure; mass damping on leaflets and chords | `mass damping` on the device; no pressure load |
| Contact | 1 `contact potential`, a surface against itself, `w_tol` 0.6 | Potential-based | 3 `contact potential`, the third declared in step 2, `w_tol` 0.3 |

What follows from this, with the state on November 28:

- **The valve path is quad4 shells plus chordae.** Both chord elements exist: trusses (regular and tension-only) and springs. The open mitral input, which uses springs, runs through closure.
- **What both applications share** is dynamic analysis, mass damping and the contact potential. All three exist as first templates. Pressure is a valve load.
- **Both inputs set `rhoi` to 0**, which in FEBio gives alpha_f = 1, alpha_m = 2, beta = 1, gamma = 1.5. That case was built first; every alpha_f is built since December 2 ([dynamics.md](dynamics.md), section 12).
- **The second open valve input** (`Dilation_Mitral.feb`, a clip) needs rigid bodies, joints, sticky contact and an interface declared in a step. All four are built for what its published step uses: a `contact potential` declared in a step, rigid bodies that the input moves read as geometry (the joints as the motion they prescribe), and `sticky` in its penalty form. The coverage report reads the public input and gives its published step as runnable (checked by hand on November 29, 2026; the input is not stored here, so no test holds it). No run of it is part of the tests and no comparison of a valve run with FEBio is claimed here: what the tiers hold are the small cases and the suite case of the pieces ([contact.md](contact.md#sticky-contact-penalty-form), [constraints.md](constraints.md)). The last step of the published clip procedure needs rigid bodies as unknowns and loads ramped to a target, both built since ([rigid_bodies.md](rigid_bodies.md)), and a lock connector, which is not.
- **Device elements.** The tri3 shell, penta6 and the three-field solid (in its penalty form) are built ([elements.md](elements.md), section 6). Per-element material axes are built too ([materials.md](materials.md)). `normal displacement` is, since November 30 ([constraints.md](constraints.md)). Several steps, which TPVR also needs, are ([steps.md](steps.md)).

## 2. The path

Every box exists on `main`, as a template or as a first draft; none is dashed any more, and what remains in each is in the table of section 3. A note in italics gives the state of a box on December 3, 2026.

```mermaid
flowchart TB
    have["Run path template<br/>static step, hex8, tet4,<br/>quad4 shell, pressure,<br/>adjoint through equilibrium"]

    dyn["Dynamics<br/>mass, mass damping,<br/>FEBio's time stepper<br/><i>template</i>"]
    chd["Chordae<br/>trusses and springs<br/><i>template</i>"]
    con["Contact in the run<br/>term, own matrix<br/><i>template</i>"]
    lin["Linear solve and<br/>nonlinear strategy<br/>sparse LU, cuDSS,<br/>FEBio's quasi-Newton<br/><i>template; preconditioners<br/>not studied</i>"]
    out["Output registry<br/>plot and log variables<br/><i>template; the closure's<br/>outputs are written</i>"]
    mat["Material layer<br/>tangent_scale and<br/>per-element axes built<br/><i>on main</i>"]

    valve(["Valve closure<br/>quad4 shells, chordae, self-contact<br/><i>the open mitral input runs</i>"])

    steps["Several steps<br/>activation by step<br/><i>template; sliding-elastic<br/>in a later step not yet</i>"]
    elem["Device elements<br/>three-field solid,<br/>penta6, tri3 shell<br/><i>template</i>"]
    cons["Constraints<br/>normal displacement,<br/>linear constraints,<br/>rigid bodies<br/><i>template</i>"]
    nsym["Non-symmetric solve<br/>line search, Broyden<br/><i>template</i>"]

    tpvr(["TPVR deployment<br/><i>no open input run yet</i>"])

    sens["Sensitivity over steps<br/><i>template, with contact<br/>and material history</i>"]

    have --> dyn --> chd --> con --> valve
    have ~~~ lin ~~~ out ~~~ mat
    lin --> valve
    out --> valve
    mat --> valve
    valve --> steps --> tpvr
    valve ~~~ elem
    elem ~~~ cons
    valve ~~~ nsym
    elem --> tpvr
    cons --> tpvr
    nsym --> tpvr
    dyn --> sens
    chd --> sens
    con --> sens

```

## 3. The notes

In the order of the path. Each note's decision points are linked.

| # | Area | Note | Decisions | Needed by | Built | Still to do |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Dynamics, mass damping, steps | [dynamics.md](dynamics.md) | [D1 to D5](dynamics.md#7-decision-points) | Both | One implicit dynamic step series at alpha_f = 1, FEBio's time stepper, consistent mass (hex8, tet4 at FEBio's one-point rule, quad4 shell, truss), mass damping (also with `C` on a load curve) and a constant body force, on whole parts as FEBio applies them. alpha_f below 1 is built since December 2 ([dynamics.md](dynamics.md), section 12) | Several steps with activation by step are built since ([steps.md](steps.md)) |
| 2 | Chordae: truss and spring elements | [trusses_and_springs.md](trusses_and_springs.md) | [C1 to C10](trusses_and_springs.md#7-decision-points) | Valve | Both elements, static and dynamic, with gradients; a constant body force on trusses (suite `dy17`) | Chords attached to rigid bodies |
| 3 | Contact in the run | [contact_in_run.md](contact_in_run.md) | [K1 to K10](contact_in_run.md#7-decision-points) | Both | The potential as a term, FEBio's form and a smooth form, objectives for coaptation, a count of facet crossings | A step cut on a crossing; gradients in the radii and the exponent (`kc` has a load curve and a gradient); a measure before contact starts. Element-pair `w_tol` is built since November 30 |
| 4 | Linear solve, nonlinear strategy, GPU | [linear_solve.md](linear_solve.md), [cudss_needs.md](cudss_needs.md) | [L1 to L6](linear_solve.md#7-decision-points) | Both | FEBio's line search; FEBio's quasi-Newton strategies (BFGS, Broyden) with `tangent_scale` as an option; sparse LU on the host; cuDSS on the device (the `gpu` extra; the default on a GPU), also with a pattern that only grows and reused factors | Preconditioners for shells; the transpose solve and a symmetric factorization with cuDSS |
| 5 | Output registry | [output.md](output.md) | [O1 to O4](output.md#5-decision-points) | Both | A registry of FEBio's plot variables read by the writers and the coverage report; 26 plot variables on December 3 (those the open mitral closure input requests, `reaction forces`, more from values the terms hold, `surface reaction force`, and the beam variables) and FEBio's log data, checked against FEBio's own files | Decisions O1 to O4; results streamed to the writer; Lagrange strain of tet4 parts; further log names |
| 6 | Elements: order of work, device elements | [elements.md](elements.md) | [E1 to E5](elements.md#7-decision-points) | Device | hex8, tet4, quad4 shell, truss, spring; since November 30: penta6, the tri3 shell, the three-field solid (with the augmented Lagrangian since December 6), FEBio's beam, and a beam with gradients ([beams.md](beams.md)) | Gradients through the augmented Lagrangian of the three-field solid |
| 7 | Constraints: normal displacement | [constraints.md](constraints.md) | [B1 to B4](constraints.md#5-decision-points) | Device | Fixed and prescribed displacements, with one value per node from a map; `slide-line`; a fixed rigid body as geometry ([shape_enforcement.md](shape_enforcement.md)); `normal displacement` with `relative`; `prescribed deformation`; since December 2: the `linear constraint` boundary condition and set, `node distance`, the rigid wall, and rigid bodies with open components ([rigid_bodies.md](rigid_bodies.md)) | Lagrange multipliers as unknowns; connectors under load |
| 8 | Sensitivity over steps | [sensitivity.md](sensitivity.md) | [S1 to S10](sensitivity.md#6-decision-points) | Gradients for both | Adjoint through one solve and a reverse sweep over the steps of a dynamic run, also with self-contact, across the boundary between analysis steps, through material history, and through tied and sticky anchors; forward sensitivities | The radii and the exponent of the contact potential; the mass; shape gradients; systems with dependent entries (rigid bodies with unknowns) |
| 9a | Shape enforcement | [shape_enforcement.md](shape_enforcement.md) | [F1 to F7](shape_enforcement.md#6-decision-points) | Valve | `sliding-elastic` with tension against a fixed rigid target, `slide-line`, the strain and contact outputs; the three public FINESSE inputs run and agree with FEBio; the augmented Lagrangian of both (since December 8, 2026), against FEBio report by report in static and dynamic runs | A target that moves; the failed steps on the largest input. Friction and two passes are built for `sliding-elastic` between two deformable bodies ([contact.md](contact.md#friction)) |
| 9 | The open valve inputs and a repair | [valve_workflow.md](valve_workflow.md) | [W1 to W6](valve_workflow.md#8-decision-points) | Valve | The closure input runs | The clip input is read by the coverage report; no run of it is held by a test. Connectors under load. Rigid bodies with open components and tied contact are built since December 2 |

Not given a note of their own:

- **Material items.** Per-element `mat_axis` (open item 3 of [integration.md](integration.md)) is built for a single material. A mixture's own `mat_axis` (open item 6) belongs to the material layer and is not built. `tangent_scale` ("Found on the way" in the same note) is built as the Newton tangent of isotropic Lee-Sacks ([materials.md](materials.md), T14 as built). Uncoupled HGO runs on the three-field solid in its penalty form since November 30 (`tests/test_three_field.py`).
- **Assembly.** Decided on November 24 (full assembly). The record is [assembly.md](assembly.md).
- **Sliding contact with friction, beams, the superelastic nitinol law.** These were design shells and are built in a first form: `sliding-elastic` between two deformable bodies, with friction ([contact.md](contact.md#friction)); FEBio's elastic beam and a two-node beam with gradients ([beams.md](beams.md)); a uniaxial superelastic law on trusses and beams ([nitinol.md](nitinol.md)). The three-dimensional nitinol law on solids is not started.

## 4. Verification: the FEBio test suite first

The principle is the one Steve gave for the verification harness: run FEBio-Warp on a FEBio input and compare with a pinned FEBio result from the same input. The inputs are taken in this order:

1. **The FEBio test suite** (https://github.com/febiosoftware/TestSuite, commit `986005f`, 549 inputs, 374 in the solid module), for each feature on its own.
2. **The open user project models** in the FEBio model repository (projects 134 and 136), for the applications.
3. **Small generated inputs** in `references/small_problems`, each mirroring a suite problem or a setting of an open model, only where neither of the first two has a case that fits.

The pilot-phase examples and data are not used for testing. They were exploratory and can mislead. Where an earlier note cites one, it is being replaced by a suite problem.

| Area | Suite problems that fit | What the suite lacks | Small input that fills it | Runs and agrees today |
| --- | --- | --- | --- | --- |
| Dynamics | `dy01`, `dy07` (hex8); `sh32`, `sh34`, `sh58` (quad4 shells); `dy10`, `dy11`, `dy13`, `dy14` (`rhoi` 1) | A simple problem at `rhoi` 0 | To add | `dy01`, `dy07`, `sh32`, `sh34`, `sh58`, and since December 2 the `rhoi` 1 problems `dy10`, `dy11`, `dy13`, `dy14` |
| Several steps | `ms01`, `ms02`, `ms03`, `ms05` (one static and one dynamic step) | A load or contact switched on by step | Added: `sh_two_step_pressure`, `bk_two_step_fix`, `bk_two_step_contact` | All four, with FEBio's time steps and iterations ([steps.md](steps.md#12-what-was-built-and-measured)) |
| Mass damping | `dy17` (on trusses) | Mass damping on solids or shells | `bk_mass_damping`, `sh_lee_sacks_pressure` | Both small inputs, and `dy17` |
| Trusses | `bt01` (static), `dy16`, `dy17` (dynamic) | Trusses sharing nodes with shells | `ch_truss_chords` | `bt01`, `dy16`, `dy17`, `ch_truss_chords`, and `shell_patch_truss_chords` for trusses that share nodes with shells |
| Springs | `di01`, `di02`, `di03` (linear), `di04` (nonlinear) | The slack curve of the mitral input | `ch_chord_slack_tension`, `ch_spring_chords` | `di01`, `di02`, `di03`, both small inputs, and the springs of the open mitral input |
| quad4 shells | `sh52`, `sh54`, `sh02`, `sh06`, `sh05`, `sh56` | Lee-Sacks on shells (no suite problem uses that material) | `sh_lee_sacks_pressure` | `sh02` to `sh06`, `sh11`, `sh54`, `sh56`, the small input |
| Pressure | `sh54`, `sh06`, `sh05`, `sh56` (shells), `oi11` (hex8) | | | The four shell problems |
| Contact potential | `co62` | Shells, self-contact, several interfaces | `bk_contact_potential_patch`, `sh_self_contact_fold`, `bk_ring_in_tube` | `co62`, the first two small inputs, and the open mitral closure. `bk_ring_in_tube` is compared through t = 1.5 ([constraints.md](constraints.md), section 6) |
| Linear solve at size | `sh11` (2,048 quad4 shells) | Shells with contact and trusses | The open mitral input | `sh11`; the mitral closure is the profile of [linear_solve.md](linear_solve.md) |
| Three-field solid | `ma34` (with a rigid body) | Uncoupled HGO without rigid bodies | `bk_hgo_three_field`, `bk_three_field_penalty`, `bk_three_field_wedges` | All three (`tests/test_three_field.py`); `bk_hgo_three_field` with the augmented Lagrangian since December 6, 2026 |
| penta6, tri3 shell | `sh25` (mixed, with a rigid wall), `sh65` (23,268 elements) | Single elements | penta6: `bk_penta6_block`, `bk_penta6_dynamic`; tri3 shell: `sh_tri3_patch`, `sh_tri3_dynamic` (all added November 30). `sh65` waits on a `bearing load` | The four small inputs (`tests/test_penta6.py`, `tests/test_tri3_shell.py`) |
| `normal displacement` | `ma49` (uses a material that is not planned) | A runnable case | `bk_normal_displacement_tube` (added November 30) | The small input (`tests/test_normal_displacement.py`) |
| Shape enforcement | None: the suite has no problem with `slide-line`, with the tension flag, or with a prescribed value from a nodal map | All of it | `sh_annulus_map`, `sl_fixed_curve`, `sl_moving_curve`, `sl_smooth_step`, `se_patch_to_target`, `se_patch_to_target_flipped`, `se_patch_to_quad_target` | The seven small inputs; the three public FINESSE inputs against FEBio 4.13.0 (not kept as tests) |
| Rigid bodies, joints, sticky contact | `rj01` to `rj17` (connectors under load, not built), `co42`, `sh30`, `sh31`; `ri01`, `ri03`, `ri07`, `dy05` | A grasp of a shell | `st_grasp_tri3`, `st_grasp_quad4`, `st_grasp_in_step`, `st_block_on_slab`, `st_block_released`; `bk_rigid_lid_moved`, `bk_rigid_lid_joint`, and those of [references/small_problems](../../references/small_problems/README.md) | The small inputs; `co42` as published, `ri01`, `ri03`, `ri07` and `dy05` since December 2 ([rigid_bodies.md](rigid_bodies.md), section 13) |
| Gradients | None. FEBio has no gradient of a solution. The `op` problems fit parameters with its optimization module | A reference gradient | Finite differences; see [sensitivity.md](sensitivity.md), decision S6 | Against finite differences and closed forms, through one solve and through the closure of the open mitral input |

The coverage report accepted 70 of the suite's solid-module inputs on December 2, 2026, and 60 of those were compared with FEBio; `tests/test_febio_suite.py` lists them with what is compared.

Three facts about the suite shape how it can be used.

- **Suite inputs carry no log data.** One of the 374 solid-module inputs requests any. The suite's own stored results are step and iteration counts, the plot file size and one value. So the comparison is with FEBio's plot file from a pinned build (decision O1 in [output.md](output.md)).
- **Iteration counts.** 167 of the 374 inputs set `max_ups` to 0. The rest use quasi-Newton updates; FEBio's strategies are built (`nonlinear="input"`), so their counts can be compared as well, and the runnable ones are ([linear_solve.md](linear_solve.md), section 6).
- **The suite repository has no license file**, so its inputs are referenced by commit and not copied. That question is already with Steve in the verification note.

The three small load terms the suite problems named above need, `nodal_load`, `nodal_force` and the constant body force (`const`, `body force`), exist.

## 5. Decisions, by who is best placed to make them

A selection. Every decision has an ID and sits in a table in its note with the options and what is proposed. This includes the notes of the earlier pull requests (M model and I/O, T materials, N contact law, V verification, R run path).

**Steve and Jeff (formulation and fidelity to FEBio)**

| ID | Decision | Note |
| --- | --- | --- |
| P1 | **Open, and asked first:** how a new term enters the system, by editing `build_system` as now or through a registry keyed by FEBio's type names | [work_plan.md](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system) |
| C1 | Chords in compression: FEBio's `linear truss` has no tension-only form | [trusses_and_springs.md](trusses_and_springs.md#7-decision-points) |
| C2 | The route to a nonlinear chord material (follows question 7 of the materials note) | [trusses_and_springs.md](trusses_and_springs.md#7-decision-points) |
| D3 | Whether to build stress at an interpolated deformation now, to use the suite's `rhoi` 1 problems | [dynamics.md](dynamics.md#7-decision-points) |
| K3 | Contact gates per element pair, as FEBio, for the reference tier | [contact_in_run.md](contact_in_run.md#7-decision-points) |
| O1 | How suite problems are compared: plot file, or a copy with log data added | [output.md](output.md#5-decision-points) |
| E1 | Quad shell formulation for valves | [elements.md](elements.md#7-decision-points) |
| S2 | The exact-tangent contract for every term | [sensitivity.md](sensitivity.md#6-decision-points) |
| R1, R2, R3 | Contract v0: unknowns by (node, variable), one term contract, FEBio's residual sign | [run_path.md](run_path.md#12-decision-points) |
| M1, M2 | Features as generic records or typed classes; where FEBio's parameter defaults come from | [model.md](model.md#9-decision-points) |
| T1 to T6 | Material trees composed before compilation, fiber geometry, fixed options, Lee-Sacks ranges, HGO at k2 = 0, the material-point reference | [materials.md](materials.md#decision-points) |
| T8, T14 | Uncoupled or coupled HGO for the vessel wall; the true tangent beside `tangent_scale` | [materials.md](materials.md#decision-points) |
| N1, N2 | Pair multiplicity in self-contact; how `kc` is specified with more than one pair class | [contact.md](contact.md#decision-points) |
| V1, V2 | The FEBio build references are pinned to; suite inputs referenced by commit, not copied | [verification.md](verification.md#decision-points) |

**Warp team (device-side structure and differentiation)**

| ID | Decision | Note |
| --- | --- | --- |
| P1 | **Open, and asked first:** how a new term enters the system, by editing `build_system` as now or through a registry keyed by FEBio's type names, and whether a Warp or Newton convention applies | [work_plan.md](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system) |
| S1 | Adjoint per converged step, or a tape over the whole run | [sensitivity.md](sensitivity.md#6-decision-points) |
| S3 | How non-differentiable choices (contact pairs, gates, step sizes) are treated | [sensitivity.md](sensitivity.md#6-decision-points) |
| L2 | Iterative or direct linear solve at application size | [linear_solve.md](linear_solve.md#7-decision-points) |
| L5 | The adjoint solve may be non-symmetric even where Newton's matrix is symmetric | [linear_solve.md](linear_solve.md#7-decision-points) |
| K2 | Contact blocks in their own matrix | [contact_in_run.md](contact_in_run.md#7-decision-points) |
| E2 | Whether shells belong in `warp.fem` | [elements.md](elements.md#7-decision-points) |
| S9 | A nodal-force term as the port to Newton, the physics library | [sensitivity.md](sensitivity.md#6-decision-points) |
| M3, M4 | Precision where a model meets Newton; elements Newton does not have | [model.md](model.md#9-decision-points) |
| T10 to T13 | How kernels are grouped and shipped, precision by domain, `warp.fem` for nonlinear solids, shells | [materials.md](materials.md#decision-points) |
| R5, R6 | Running the forward solve without recording it; a direct solver or stronger preconditioner for shells | [run_path.md](run_path.md#12-decision-points) |
| N3, N7 | Integration weights where exact derivatives matter; precision of contact queries and kernels | [contact.md](contact.md#decision-points) |

**Ryan (solvers and assembly)**

| ID | Decision | Note |
| --- | --- | --- |
| L2, L4 | Solver choice, and indefinite tangents from slack chords and contact | [linear_solve.md](linear_solve.md#7-decision-points) |
| K2 | One operator or a summed matrix for structure and contact | [contact_in_run.md](contact_in_run.md#7-decision-points) |
| T9 | What the MFEM exchange returns from the material layer | [materials.md](materials.md#decision-points) |

**Andras (3D Slicer and SlicerHeart)**

| ID | Decision | Note |
| --- | --- | --- |
| M5, M6, M7 | How SlicerHeart gets the code; units and coordinate system; a FEBio model in the Slicer scene | [model.md](model.md#9-decision-points) |

**MJ (scope and order)**

| ID | Decision | Note |
| --- | --- | --- |
| C4, C5 | Trusses before springs; an open valve input with truss chordae | [trusses_and_springs.md](trusses_and_springs.md#7-decision-points) |
| L1 | Measure Warp's preconditioners and try cuDSS before choosing between an iterative and a direct solve | [linear_solve.md](linear_solve.md#7-decision-points) |
| S4 | Which parameters are differentiable from the start | [sensitivity.md](sensitivity.md#6-decision-points) |
| V3 | Where larger references live once fields are compared | [verification.md](verification.md#decision-points) |
| M8, R8 | Decided November 27: the test fixture of pull request 5 was corrected before the merge | [model.md](model.md#9-decision-points) |

## 6. Adjoints and automatic differentiation

FEBio has forward-mode automatic differentiation by dual numbers (`FECore/ad.h`), used locally, for example for the tangents of `neo-Hookean AD` and `Mooney-Rivlin AD`. It has no adjoint, that is, no derivative of a solution with respect to a parameter through the solve. Its parameter identification goes through its optimization module, which reruns the forward model. So this is the part of the design that FEBio does not specify, and where the choices are FEBio-Warp's own.

What that means for each area:

| Area | What gradients require of it | State |
| --- | --- | --- |
| Every term | `update` and `residual` written as kernels the tape can differentiate, with inputs and outputs declared; `linearize(exact=True)` returning the true derivative | In the run path template |
| Materials | Parameters as device arrays; the unscaled tangent beside `tangent_scale` | Parameters done. The term `tangent_scale` adds is built beside the exact tangent, for Newton only, and applied by default where an input states it; the adjoint has the exact tangent ([materials.md](materials.md), T14 as built) |
| Pressure | The exact follower-load tangent beside FEBio's symmetrized one | Done in the template, with a measured wrong-sign gradient when the symmetrized one is used |
| Dynamics | Velocity and acceleration in the State; the exact damping tangent | Built; the exact tangent is the default |
| Trusses | Nothing extra: FEBio's truss tangent is exact and the law is smooth. Area, modulus and rest length as arrays | Built |
| Springs | The corner of the slack curve handled as a fixed choice | Built, with a rounded corner as an option |
| Contact | Pairs and gates frozen at each converged state | Built for every state of a run, with the smooth form of the law. `kc` carries a gradient; the radii and the exponent do not yet |
| Linear solve | A non-symmetric transpose solve: GMRES or BiCGSTAB, or the transpose solve of cuDSS from Newton's factors | The sparse LU and cuDSS solve the transpose system today by a new factorization; reuse of Newton's factors is not built |
| Boundary values | Prescribed values as device arrays | Proposed (B2). Enforcement penalties of the sliding-elastic interface and the slide line carry gradients; a nodal map is still a host array |
| Output | Outputs used as objectives written as kernels | Built for chord tension, chord force on a node set and the smooth contact measures |
| Three-field solid | Its tangent checked against finite differences before use | Open (E5) |

Known places where FEBio's Newton tangent is not the derivative of the residual: the symmetrized pressure stiffness, `tangent_scale`, and the `mass damping` stiffness (C/dt in FEBio; the derivative is C gamma/(beta dt)). The last was found in the source while writing these notes. Three more were found while the features were built and are in the table of [sensitivity.md](sensitivity.md), section 4: the contact potential with FEBio's weights, the `slide-line` stiffness and the `sliding-elastic` stiffness.

How a gradient is checked when FEBio has none is decision S6: finite differences of FEBio-Warp, closed forms on single elements, central differences of two FEBio runs on a suite problem, and recovery of the parameter in one of the suite's `op` problems.

## 7. What was built, and a possible order from here

The order proposed in v0.2 was followed for its steps 1 to 7, in two days, ahead of review; its step 8, a leaflet patch with truss chordae, was passed over in favor of the open mitral input itself.

| Step of v0.2 | Piece | State |
| --- | --- | --- |
| 1 | Nodal force and constant body force terms | Built |
| 2 | Truss domain, static | Built; `bt01` agrees |
| 3 | Dynamics at default parameters, mass, mass damping | Built; `dy07`, `dy16`, `sh58` agree |
| 4 | Spring domain | Built; `di01` to `di03` and the small inputs agree |
| 5 | Preconditioner measurements | Replaced by direct solves: sparse LU on the host, cuDSS on the device. Preconditioners not studied |
| 6 | Contact as a term | Built; `co62`, the small inputs and the mitral closure agree |
| 7 | Gradient over a few dynamic steps | Built, through the whole closure |
| 8 | A leaflet patch with truss chordae, pressure, mass damping and self-contact | Not made; the open mitral input took its place |

From here, for planning only. The valve rows are detailed in [valve_workflow.md](valve_workflow.md), whose order is still being settled.

| Order | Piece | Why | Verified by |
| --- | --- | --- | --- |
| 1 | The outputs the open inputs request (contact gap and pressure, discrete element force, Lagrange strain, relative volume, shell thickness, log files), through the registry. **Built November 29** ([output.md](output.md)); the TPVR input's `surface reaction force` is not | The closure cannot be read in FEBio Studio or by the published post-processing without them | FEBio's plot and log files of a small case with the closure's Output section, and FEBio's log files of the closure |
| 2 | A comparison runner against a pinned FEBio build with Pardiso; the closure as a kept test | Every later piece is checked by it | Itself |
| 3 | Several steps, activation by step, parameters on a load curve (built: [steps.md](steps.md), and `kc` and `C` on a load curve) | The clip input, TPVR, and any repair followed by loading | `ms01`, `ms02`, `ms03`, `ms05`; `bk_two_step_contact`, a two-step input with an interface added |
| 4 | Rigid parts, sticky and tied contact (built: `tied-node-on-facet` and `tied-elastic`, [contact.md](contact.md#tied-contact-node-on-facet-penalty-form); rigid bodies with open components, [rigid_bodies.md](rigid_bodies.md)) | The clip input; sutures | `co42`, `sh30`, `sh31`, `co26`; `Dilation_Mitral.feb` against FEBio's run |
| 5 | The small pieces that hold suite problems back: alpha_f below 1, built December 2 (the constant body force is built: `dy01`, `sh32`, `sh34`, `dy17` pass; tet4 mass is built since November 30: `bk_tet4_mass_damping`) | The `rhoi` 1 problems | Those problems |
| 6 | Quasi-Newton and `tangent_scale`, to follow FEBio's iteration path. Built as the choices `nonlinear` and `material_tangent` | Iteration counts on the 207 suite inputs that use them; harder closures | Suite iteration counts: observed equal on 16 of the 18 runnable one-step problems FEBio ran with BFGS, and on the four two-step ones |
| 7 | Device path: three-field solid, penta6, tri3 shell, `normal displacement`, per-element axes. Built November 30 to December 2 | TPVR | `bk_hgo_three_field`, single elements, a small tube |
| 8 | Gradients: the radii and the exponent of the contact potential, a measure before contact starts, material history (built December 2) | Optimization of a repair | Finite differences |

## 8. What these notes depend on

Four choices made in the open drafts carry through every note. If review changes one, this is what moves.

| Choice | Where it is proposed | Notes it affects |
| --- | --- | --- |
| Unknowns numbered by (node, variable), 3x3 blocks, constrained components masked | Run path, point 1 for review | All; most of all dynamics (velocity and acceleration arrays), constraints and the linear solve |
| FEBio's residual sign (external minus internal) in every term | Run path, point 3 | Contact in the run |
| Dedicated kernels for hex8 (the default since November 28), tet4 (the default since December 2) and quad4 shells; `warp.fem` for hex8 and tet4 on request | Run path, section 5 | Elements |
| One `Term` contract for domains, loads, trusses, springs and contact | Run path, point 2 | Dynamics, chordae, contact in the run |

## 9. What was found while writing these

Each is stated in the note named, with its source.

| Finding | Note |
| --- | --- |
| The FEBio test suite has three truss problems, and one of them (`dy17`) is its only problem with mass damping. | [trusses_and_springs.md](trusses_and_springs.md), [dynamics.md](dynamics.md) |
| FEBio's `linear truss` carries compression, and its stiffness is the exact derivative of its force. | [trusses_and_springs.md](trusses_and_springs.md) |
| Both application inputs use `rhoi` 0. No simple suite problem does; the suite's small dynamic problems use the defaults or `rhoi` 1. | [dynamics.md](dynamics.md) |
| FEBio's `mass damping` stiffness is C/dt, not the derivative of its force. | [dynamics.md](dynamics.md), [sensitivity.md](sensitivity.md) |
| On a surface with free edges the exact pressure tangent differs from FEBio's symmetrized form, so the adjoint solve is expected to be non-symmetric even for the mitral case. Not yet measured on the mitral case; the solves in use (sparse LU, cuDSS) do not assume symmetry. | [linear_solve.md](linear_solve.md) |
| cuDSS, suggested in review, solves with the transpose from existing factors. As we understand it, the adjoint would then cost two substitutions where Newton's tangent is the exact one. Tried since as an optional solve; the transpose solve from existing factors is not yet used. | [linear_solve.md](linear_solve.md), [cudss_needs.md](cudss_needs.md) |
| Both applications set `w_tol` above zero, where the contact draft and FEBio apply the gate differently. | [contact_in_run.md](contact_in_run.md) |
| FEBio's penta6 solid and tri3 shell use the same six integration points and weights. | [elements.md](elements.md) |
| FEBio runs uncoupled materials on hex8 and penta6 as `three-field-solid` by default, and not on tet4. | [elements.md](elements.md) |
| Warp 1.19.0 has an approximate inverse preconditioner (`FSAI`) and block-Jacobi variants; `FSAI` was run once and neither was studied. The run path's iterative solves use scalar Jacobi. | [linear_solve.md](linear_solve.md) |
| TPVR file 3599 has no pressure load. | Section 1 |

## 10. How these notes are meant to be reviewed

The notes are documents, and no area needs a pull request of its own until code for it starts. Since November 27 the notes are on `main`, and they are where planning happens: comment on a note or a decision table through an issue or a small pull request that edits the note. When code for an area begins, it comes as short-lived pull requests against `main`, each with the full test tier run on CPU and on a GPU ([CONTRIBUTING](../../CONTRIBUTING.md)).

## 11. What was checked, and what was not

Checked on November 26, 2026, for v0.2:

- The two application inputs, read directly, and the full text of arXiv 2411.09599.
- FEBio source at `e4df3f8`: the solid solver (time integration, residual and stiffness passes), `FEMassDamping`, the shell and solid domains (mass, inertial force, body force), `FELinearTrussDomain`, `FETrussMaterial`, `FEElasticTrussDomain`, `FEDiscreteElasticDomain`, `FENonlinearSpring`, `FEPrescribedNormalDisplacement`, `FESolidDomainFactory`, `FEModelBuilder` (element defaults), `FEElementTraits` (integration points), `FE3FieldElasticSolidDomain`, `FEContactPotential`, `FEAnalysis`, `FECore/ad.h`, and the registrations in `FEBioMechModule.cpp`.
- The FEBio test suite at `986005f`: every input scanned for module, analysis, elements, materials, domains, contact, loads, boundary conditions, time integration and quasi-Newton settings, and requested output.
- Warp 1.19.0 as installed: `warp.optim.linear` (solvers, preconditioner types, `FSAI`), `warp.sparse`, and the geometry types of `warp.fem`.

Checked on November 28, 2026, for v0.3:

- The "runs and agrees today" column of section 4 and the tables of sections 3 and 7, against the coverage report of each named input (`python -m febio_warp inspect`) and against the tests on `main`.
- The measurements are those of the linked notes, made on CPU and on a GPU (a workstation with two Quadro RTX 8000), with FEBio 4.13.0 at `e4df3f8` as the reference build.

Checked on December 3, 2026: the status paragraph, the diagram and the rows changed that day, against the code and the tests on `main` at `8b1b806`. No measurement was rerun.

Not checked:

- TPVR files 3598 and 3600 to 3603 were not re-read. Statements about TPVR are from file 3599, and no TPVR input has been run.
- Whether an open valve input with truss chordae exists in the FEBio model repository.
- The decisions of section 5 were not re-read against what was built; a decision listed there may have been settled in its note since.
