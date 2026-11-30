# Work plan: what can be built in parallel, and what has to be agreed first

First template for discussion, November 26, 2026. For Steve Maas, Jeff Weiss, Ryan Black, the Warp team and the Jolley Lab. A proposal for how to organize the work, not an assignment. Nothing here is settled.

**Status, November 27, 2026.** The first implementations (model and I/O, materials, contact, the run path template) are on `main` and tested on CPU and on a GPU, so stage 0 is partly done: A is in place, B exists as a template whose four choices still need an answer, and C is not built. No work package has started. The packages, lanes and milestones below are unchanged.

**Status, November 28, 2026.** First templates are now on `main` for several packages, written ahead of the plan's order to learn what a valve run needs: trusses and springs, nodal loads, one dynamic step series with mass damping, two direct linear solves (a sparse LU on the host and, optionally, cuDSS on the device), FEBio's line search, and the contact potential as a term of a run. Each agrees with FEBio on small cases and on problems of the FEBio test suite, and the notes say what was measured. The open mitral input runs end to end through leaflet closure and agrees with the FEBio results stored for it, to half a percent in leaflet stress, over the whole of FEBio's run ([contact_in_run.md](contact_in_run.md)). Later the same day the next pieces of that note's plan were built: a smooth contact tier (now the default), contact in the adjoint, gradients through the steps of a dynamic run, and smooth measures of coaptation. In the terms of section 6, milestone M2 is reached in substance (the input runs and agrees with FEBio; the output registry W7, `tangent_scale` W12 and quasi-Newton W13 were not needed for that; all three are built since, the registry as a first template on November 29), and M4 is reached on the M2 input with its chord springs in place of a patch with trusses: the gradient of a closure measure with respect to every chord, leaflet and load parameter ([sensitivity.md](sensitivity.md)). M1 was passed over. What a valve repair needs beyond closure, and a proposed order for it, is in [valve_workflow.md](valve_workflow.md). Also built that day, outside the packages of this plan: the terms FEBio FINESSE uses for shape enforcement (`sliding-elastic` with tension against a fixed rigid target, `slide-line`, prescribed values per node from a map), with which the three public FINESSE inputs run and agree with FEBio ([shape_enforcement.md](shape_enforcement.md)), and two cuDSS methods for a pattern that changes ([linear_solve.md](linear_solve.md), section 6). The packages and milestones below are unchanged and have not been re-ordered against this. Where the code differs from FEBio is collected in [deviations.md](deviations.md). **Added by November 29, 2026:** the remaining small loads (a constant body force, load curves on parameters, body loads on an element set; W1), FEBio's quasi-Newton strategies and `tangent_scale` as options (W13, W12), and several analysis steps with activation by step (W9, [steps.md](steps.md)); the table of section 3 has the state of each package.

**What this is.** The design notes say what has been explored and what needs deciding. This page turns them into a plan in which several people can work on different parts at the same time. It names the few things that must be agreed first, splits the rest into work packages that do not touch each other's files, and says how each one is known to be done.

**How to read it.** Section 1 is the shape of the plan. Section 2 is the short list that blocks everything else. Section 3 is the work packages. Section 5 is how a person picks one up.

## 1. The shape

The notes in italics give the state on November 29, 2026; boxes without one have no code.

```mermaid
flowchart TB
    subgraph s0["Stage 0: agree the spine (serial)"]
        a["A. Model and I/O<br/><i>on main</i>"]
        b["B. Contract v0<br/>unknowns, terms,<br/>State, sign<br/><i>template on main,<br/>to be agreed</i>"]
        c["C. Comparison runner<br/><i>31 suite problems<br/>against stored values;<br/>field comparison<br/>not built</i>"]
    end

    subgraph s1["Stage 1: work packages (parallel lanes)"]
        valve["<b>Valve lane</b><br/>W2 Truss domain <i>template</i><br/>W4 Spring domain <i>template</i>"]
        dyn["<b>Dynamics lane</b><br/>W1 Small loads <i>built</i><br/>W3 Dynamics, mass damping<br/><i>template</i><br/>W9 Steps and activation<br/><i>template</i>"]
        sol["<b>Solver lane</b><br/>W6 Linear solve <i>template</i><br/>W13 Line search,<br/>quasi-Newton <i>built</i>"]
        con["<b>Contact lane</b><br/>W5 Contact as a term <i>template</i>"]
        sup["<b>Support</b><br/>W7 Output registry <i>template</i><br/>W12 Material items<br/><i>tangent_scale built</i>"]
        dev["<b>Device lane</b><br/>W10 Three-field, wedge,<br/>tri3 shell<br/>W11 Normal displacement"]
        ad["<b>Gradient lane</b><br/>W8 Sensitivity over steps<br/><i>template</i>"]
        valve ~~~ sol ~~~ sup
        dyn ~~~ con ~~~ dev
    end

    subgraph s2["Stage 2: milestones (integration)"]
        m1(["M1 Valve patch<br/>quad4 shells, trusses,<br/>pressure, damping,<br/>self-contact<br/><i>needs W2, W3, W5, W6</i>"])
        m2(["M2 Open mitral input<br/><i>needs M1, W4, W7, W12;<br/>runs, agrees with FEBio</i>"])
        m3(["M3 Open TPVR input<br/><i>needs W9, W10, W11</i>"])
        m4(["M4 Gradient of a<br/>closure measure<br/><i>needs M1, W8;<br/>done on the M2 input</i>"])
    end

    s0 --> s1
    s1 --> s2
    m1 --> m2
    m1 --> m4
    m4 ~~~ m3
```

## 2. Stage 0: the spine

Three things every work package depends on. They are the serial part of the plan, and the most useful review time is spent here.

| | What | Where it is | What is asked |
| --- | --- | --- | --- |
| A | The model and the reader | On `main` (pull request 5), [model.md](model.md) | Done as a first implementation; review continues on the note's decision points |
| B | Contract v0: unknowns numbered by (node, variable) in 3x3 blocks; constrained components masked; one `Term` contract for domains, loads and contact; FEBio's residual sign; State apart from the model | On `main` as a template (pull request 6), [run_path.md](run_path.md), [decisions R1 to R3](run_path.md#12-decision-points) | A yes, a no, or a change on each of the four. Once given, the contract is frozen as v0 and packages build against it |
| C | A comparison runner: run a FEBio test suite input in FEBio-Warp and compare with the plot file of a pinned FEBio build | In part: 31 suite problems are compared with the values the suite stores (`tests/test_febio_suite.py`). Fields are compared with FEBio's plot file for suite `co62` and the small output cases (`tests/test_valve_outputs.py`; [output.md](output.md) decision O1); a general runner is not built, and the suite stores no plot file | Agreement on plot file or added log data, and on the pinned build |

B is the one that matters most. If numbering or the term contract changes after packages start, each of them is reworked. If they are frozen as v0, even provisionally, packages can proceed, and a later change is one migration.

C can start now. It does not depend on B, and every package's definition of done uses it. It is the most useful next piece of code.

## 3. Stage 1: work packages

Each package owns its files, attaches through contract v0, and is done when the named FEBio test suite problems agree with FEBio. "Decisions" are the ones that block the package; the rest of each note's decisions can be made as the work proceeds.

| ID | Package | Note | Owns | Depends on | Done when | Decisions first |
| --- | --- | --- | --- | --- | --- | --- |
| W1 | Small loads: `nodal_load`, `nodal_force`, constant `body force` | [trusses_and_springs.md](trusses_and_springs.md), [dynamics.md](dynamics.md) | `loads/` (new files) | B | Used by the problems below | none |
| W2 | Truss domain | [trusses_and_springs.md](trusses_and_springs.md) | `elements/` (truss) | B, W1 | `bt01`; with W3 `dy16`, `dy17` | C1 |
| W3 | Dynamics, mass, mass damping | [dynamics.md](dynamics.md) | `analysis/`, mass in each domain | B, W1 | `dy01`, `dy07`, `sh32`, `sh34`, `sh58`; `bk_mass_damping` | D2, D4 |
| W4 | Spring domain | [trusses_and_springs.md](trusses_and_springs.md) | `elements/` (discrete) | B | `di01` to `di04`, `ch_chord_slack_tension` | none |
| W5 | Contact as a term | [contact_in_run.md](contact_in_run.md) | `contact/` | B | `co62`, `bk_contact_potential_patch`; then `sh_self_contact_fold` | K1, K3 |
| W6 | Linear solve: interface, preconditioner measurements, and a first trial of cuDSS as a direct solver on the device | [linear_solve.md](linear_solve.md) | `solvers/linear/` | B | Measurements 1, 2 and 7 on `sh11` reported; a recommended method | L1, L2 |
| W7 | Output registry | [output.md](output.md) | `results.py`, producers per term | B, C | `relative volume` and `Lagrange strain` on any suite problem that runs | O1 |
| W8 | Sensitivity over steps | [sensitivity.md](sensitivity.md) | `sensitivity/` | W3 | Adjoint against finite differences over three dynamic steps, one hex8 and one truss | S1, S2, S3 |
| W9 | Several steps and activation | [steps.md](steps.md) | `analysis/` | W3 | `ms01`, `ms02`, `ms03`, `ms05` | none |
| W10 | Device elements: three-field solid, wedge, tri3 shell | [elements.md](elements.md) | `elements/` (new files) | B, W12 | `bk_hgo_three_field`; single penta6 and tri3 shell elements | E3, E4 |
| W11 | `normal displacement` | [constraints.md](constraints.md) | `constraints/` | B | A small tube input, to add | none |
| W12 | Material items: `tangent_scale`, per-element axes | [materials.md](materials.md) | `materials/` | The material layer on `main` | Coverage report no longer lists them on the open inputs | none |
| W13 | Line search and quasi-Newton | [linear_solve.md](linear_solve.md) | `solvers/nonlinear/` | W5, W6 | Iteration counts of suite problems with `max_ups` 10 | L6 |

### State of the packages, November 29, 2026

First templates of most packages were written in three days by one lane, ahead of the freeze of contract v0 and ahead of review, to learn what a valve run needs. "Done when" is the column of the table above.

| ID | Built | Of its "done when" | Still to do |
| --- | --- | --- | --- |
| W1 | `nodal_load`, `nodal_force`, constant body force (`const`, `body force`); load curves on mass damping `C` and contact `kc`; the four extend modes of a load curve; body loads on an element set as FEBio applies them | Used by `bt01`, `di03`, `dy16`; `dy01`, `dy02`, `dy17`, `sh10`, `sh32`, `sh34` | A body force that varies in space |
| W2 | Truss domain, regular and tension-only, with mass | `bt01`, `dy16`, `dy17` | |
| W3 | One implicit dynamic step series at alpha_f = 1, FEBio's time stepper, mass damping | `dy07`, `sh58`, `bk_mass_damping`, `dy01`, `dy02`, `dy17`, `sh32`, `sh34` | tet4 mass; alpha_f below 1 |
| W4 | Spring domain | `di01` to `di03`, `ch_chord_slack_tension` | `di04` |
| W5 | The contact potential as a term, FEBio's form and a smooth form | `co62`, `bk_contact_potential_patch`, `sh_self_contact_fold`, and the open mitral closure | Element-pair `w_tol` |
| W6 | Sparse LU on the host, cuDSS on the device (optional), also with a pattern that only grows and factors reused across solves | Measured on plates, on the mitral closure and on the public FINESSE inputs | The measurements on `sh11` as listed; preconditioners; the transpose solve and a symmetric factorization |
| W7 | A first registry of plot variables, read by the plot file writer, the VTKHDF writer and the coverage report; the plot variables and the log data the open mitral closure input requests ([output.md](output.md)) | Each plot variable against a FEBio plot file and the log data against FEBio's files on a small case with the closure's Output section; suite `co62`; the closure's log files | Decisions O1 to O4; streaming; Lagrange strain of tet4; more log names |
| W8 | A reverse sweep over the steps of a dynamic run, with self-contact, and across the boundary between analysis steps | Against finite differences on small cases and through the mitral closure | Material history; the radii and the exponent of the contact potential; the mass |
| W9 | The steps of a model run in sequence, each with its own `Control` and with its conditions, loads and interfaces acting while it runs ([steps.md](steps.md)) | `ms01`, `ms02`, `ms03`, `ms05`, with FEBio's time steps and iterations; three generated two-step inputs against FEBio | A static step after a dynamic one; `Rigid`, `Initial` and `Constraints` sections in a step; a `sliding-elastic` interface declared in a later step |
| W10 | Nothing | | All of it |
| W11 | Nothing | | All of it |
| W12 | `tangent_scale` as the Newton tangent of isotropic Lee-Sacks, beside the exact tangent ([materials.md](materials.md), T14 as built) | The shell patch with `tangent_scale` 2 takes FEBio's iterations step by step | Per-element axes |
| W13 | FEBio's line search; FEBio's BFGS and Broyden strategies as the option `nonlinear="input"` | Iteration counts observed equal to FEBio's on the suite problems that use full Newton and, with the option, on 16 of the 18 that FEBio ran with BFGS ([linear_solve.md](linear_solve.md), section 6) | The choice of the default strategy |
| (none) | Shape enforcement: `sliding-elastic` with tension against a fixed rigid target, `slide-line`, prescribed values per node from a map, a fixed rigid body as geometry | Seven small FEBio references; the three public FINESSE inputs against FEBio | Friction, two passes, augmented Lagrangian; the failed steps on the largest input (decision F7) |
| C | 31 suite problems against the suite's stored step count, iteration count and solution norm; `tools/suite_scoreboard.py` runs all 37 that the coverage report accepts | | A general runner for fields against the plot file of a pinned FEBio build (done for suite `co62` and the small output cases) |

Packages to add, proposed in [valve_workflow.md](valve_workflow.md) for the open clip input and for a repair, with no ID until they are agreed: rigid parts with prescribed motion (built November 29, as geometry); sticky contact (built November 29 in its penalty form, [contact.md](contact.md#sticky-contact-penalty-form)) and tied contact; rigid bodies as unknowns, and joints.

What can start now, with no dependence on each other: W7, W10, W11, the per-element axes of W12, and C. The templates of W1 to W6, W8 and W13 are open for review and for a second pair of hands; none is settled.

### Lanes

Packages grouped by who is placed to carry them. Groups first; a name appears only as a suggestion to be confirmed with that person. Review and decisions on formulation stay with the FEBio team throughout, and input on device-side structure and differentiation is sought from the Warp team.

| Lane | Packages | Group | Suggested lead, to confirm |
| --- | --- | --- | --- |
| Spine | A, B, C | Jolley Lab drafts; FEBio team reviews and decides | |
| Valve | W2 truss, W4 springs, milestones M1 and M2 | Jolley Lab, valve modeling | Seda Aslan |
| Dynamics | W1 small loads, W3 dynamics and mass damping, W9 steps | Jolley Lab, mechanics | |
| Solver | W6 linear solve, W13 line search and quasi-Newton | Jolley Lab, solvers; Warp team input on preconditioners and factorization | Ryan Black |
| Contact | W5 contact as a term | Jolley Lab, mechanics; FEBio team on the gates | |
| Gradient | W8 sensitivity over steps, milestone M4 | Jolley Lab; Warp team input on the tape and the adjoint | |
| Device | W10 device elements, W11 normal displacement, milestone M3 | Jolley Lab, device modeling | |
| Support | W7 output, W12 material items, the comparison runner | Jolley Lab; FEBio team on the pinned build | |

A lane can be carried by a person working with coding agents. The packages are sized for that: one note, one set of files, one set of suite problems.

### Where packages would collide

| Shared place | Packages | How to avoid it |
| --- | --- | --- |
| `select_domain`, `select_load` and `build_system` in `analysis/steps.py` | Every package that adds a term | Decision P1 below, which is open. With a registry a new term would register itself and not edit a shared function; until it is answered, a package adds its own branch and touches no other |
| `analysis/steps.py` (`run`) | W3, W9 | W9 after W3, same lane |
| `solvers/nonlinear/newton.py` | W3 (time integration), W5 (step limit), W13 | W3 first; W5 adds its rule through a hook the term provides; W13 last |
| `State` | W3 (velocity, acceleration), W8 (history, stored pairs) | W3 defines the layout as part of decision D2 |
| The coverage report | Every package | Each package only adds its own names |

## 4. Decision points of the plan itself

### P1, the first open question: how a new term enters the system

**State: open. Work continues with option (a) in the meantime.** This is the one statement of the question; the README, [run_path.md](run_path.md#9-points-for-review) and [remaining_areas.md](remaining_areas.md#5-decisions-by-who-is-best-placed-to-make-them) link here.

> **Open question for the FEBio and Warp teams: how should a new term enter the system?** Today every new domain, load, interface or constraint is added by editing `select_domain`, `select_load` or `build_system` in `analysis/steps.py`, together with its entry in the coverage functions beside them. FEBio registers each class under its type string and creates it through a factory. Would a registry keyed by FEBio's type names, where a term registers its own builder, be the structure you would choose here, and is there a Warp or Newton convention it should follow? Work continues the current way in the meantime, and a change would be one migration.

What the two factual sentences rest on, as read on November 28, 2026:

- **This code** (`analysis/steps.py` on `main`). `select_domain` is one function with a branch per kind of part. `select_load` has a branch per load type, and `mass damping` is taken apart from it in `build_system`. Contact interfaces, the springs of the Discrete section and the `slide-line` constraint are each a branch of `build_system`. The coverage report has its own functions per family (`domain_support`, `load_support`, `contact_support` and others). One small table keyed by FEBio's type name is already there: `LOADS`, which the coverage report reads.
- **FEBio** (source at `e4df3f8`; our reading of the source, not a statement from the FEBio team). `REGISTER_FECORE_CLASS(theClass, "type")` in `FECore/FECoreKernel.h` makes a factory object that records the class's super-class ID and type string and adds itself to the kernel; `FECoreKernel::Create(superClassID, type, model)` finds the factory and creates the object. The registrations of a module are written in one function, for example `FEBioMech::InitModule` in `FEBioMech/FEBioMechModule.cpp`, and not in each class's own file. A domain whose type the input does not name is one step further: `FESolidDomainFactory::CreateDomain` chooses the type string from the element and the material class, then creates it through the same registry.

So two forms of option (b) can be told apart, and we do not know which a reviewer would prefer: a registry each term's module adds itself to, or one list per package in FEBio's manner. Either would replace the branches named above. What a migration would touch now that several analysis steps are built is set out in [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch).

### The decisions

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| P1 | How a new term enters the system | (a) Each package edits `select_domain` or `build_system`. (b) A registry keyed by FEBio's type names, where a package registers its own builder | **Open, and the first question of the plan** (stated above). The plan leaned to (b), since it would let packages land in any order without conflicts and resembles how FEBio registers classes. Work continues with (a) until it is answered | Steve, Jeff, Warp team |
| P2 | Whether contract v0 is frozen before its review is complete | (a) Wait. (b) Freeze provisionally on the four choices, with one planned migration if review changes them | (b). The template is on `main`, so packages can already build against it | Steve, MJ |
| P3 | How a package is tracked | (a) A pull request per package from the start. (b) The lanes table on this page, with coordination where the team already talks; a draft pull request opened only when a package has code | Decided November 27: (b), without long-lived drafts. Notes hold the plan, and code comes as short-lived pull requests against `main`. The README table links each area to its note and its decisions, and this page says who has what | MJ |
| P4 | The reference tier and the faster tier | (a) Every package delivers the reference tier first (double precision, matches FEBio). (b) Some packages go straight to GPU performance | (a), except W6, whose purpose is performance | Team |
| P5 | Who needs a GPU and a pinned FEBio build | W6 needs a GPU. C and every "done when" need the pinned FEBio build, with Pardiso for the non-symmetric inputs | GPU: settled for testing. Every package runs its tests on a GPU as well as on CPU ([CONTRIBUTING](../../CONTRIBUTING.md#writing-and-running-tests)); a workstation GPU is used for this, and the GPU runner in CI is started by hand only, because it is billed. The pinned FEBio build is still to settle | MJ, Steve |

## 5. Picking up a package

1. Read the package's note: what FEBio does, what is proposed, what has been explored, its decision points.
2. Check that the decisions listed for the package in section 3 have an answer. If not, that is the first conversation.
3. Work on a branch named `username/short-description`, in the files the package owns. Branch from `main` and do not stack branches on each other.
4. Done means: the named suite problems agree with FEBio through the comparison runner; the tangent agrees with finite differences of the residual; a gradient check passes for every parameter the term exposes; the tests take their device from `tests/support.py` and pass on CPU and on a GPU; the coverage report and the note are updated.
5. Open a pull request against `main` when there is code to look at, keep it small, and merge it once the full test tier passes on CPU and on a GPU. A package can land in several such pull requests. The note stays in `docs/design/` and is updated with it.

## 6. Stage 2: milestones

| | Milestone | Needs | Input |
| --- | --- | --- | --- |
| M1 | A quad4 leaflet patch with truss chordae, pressure, mass damping and self-contact | W2, W3, W5, W6 | Made in small on November 29: `vl_fold_truss_chords`, which agrees with FEBio ([trusses_and_springs.md](trusses_and_springs.md), section 13). The closure is driven by a prescribed motion with 1 kPa of pressure; a patch closed by full pressure is not made |
| M2 | The open mitral input | M1, W4, W7, W12; W13 to match its step sequence | Project 134, `P2Prolapse_Mitral.feb`. Runs and agrees with FEBio; its requested outputs (W7) are written since November 29 ([output.md](output.md)). W12 (`tangent_scale`) and W13 are built as options since; with them the step and iteration counts of the closure are of the same order as FEBio's and not the same ([linear_solve.md](linear_solve.md), section 6) |
| M3 | An open TPVR input | W3, W5, W9, W10, W11, W12, a non-symmetric solve | Project 136 |
| M4 | The gradient of a closure measure with respect to chord cross-sectional area | M1, W8 | The M1 input. Done on the M2 input, with respect to the rest length and force curve of every chord spring |
| M5 | The open clip input, first stage | W9, and the packages to add of section 3 | Project 134, `Dilation_Mitral.feb`, against a FEBio 4.13.0 run |

M1 and M4 are the first results that show what FEBio-Warp adds: a valve-like problem on the GPU, and a gradient FEBio does not provide.

## 7. What is not in this plan

Beams, sliding contact with friction (without friction and against a fixed rigid target it is built, [shape_enforcement.md](shape_enforcement.md)), and the superelastic nitinol law. Each has a reserved place in the notes and no package yet. Rigid bodies, joints and sticky contact were on this list until November 28; the open clip input needs them, and [valve_workflow.md](valve_workflow.md) proposes packages for them.
