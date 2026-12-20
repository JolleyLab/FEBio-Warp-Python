# Work plan (draft): work packages and milestones, with the state of each

Draft. First written November 26, 2026, as a proposal for how several people could work in parallel; revised November 30, 2026, to say what has been done and what remains. For Steve Maas, Jeff Weiss, Ryan Black, the Warp team and the Jolley Lab. It is not an assignment of work, and nothing here is settled.

**How this page is used now.** The plan proposed an order: agree the spine, build the packages in parallel lanes, then integrate. That order was not followed. First implementations of most packages were written between November 26 and 30 by one lane, ahead of the freeze of contract v0 and ahead of review, to learn what a valve run needs. The page is kept as a record of the packages, their definitions of done and the milestones, with the state of each, and as the place where decision P1 is stated. The lanes table of the first version, with suggested leads, is taken out. The current picture by area is the [README table](../../README.md#design-and-status) and [remaining_areas.md](remaining_areas.md); what is open, and who is asked, is in [open_questions.md](open_questions.md).

**Status, November 30, 2026.** Of the spine, A is on `main`, B is on `main` as a template whose four choices still need an answer, and C is built in part. Packages W1 to W9 and W13 have first implementations on `main`, and of W12 `tangent_scale` is built; each agrees with FEBio on small cases and on problems of the FEBio test suite, and the notes say what was measured. W10 and W11 have no code. Built outside the packages of the first version: shape enforcement ([shape_enforcement.md](shape_enforcement.md)), rigid parts that the input fixes or moves ([constraints.md](constraints.md)), sticky contact in its penalty form ([contact.md](contact.md#sticky-contact-penalty-form)), and truss laws for chordae ([trusses_and_springs.md](trusses_and_springs.md)). Of the milestones, M2 and M4 are reached, M1 is made in small, M5 runs and is held by a test (a GPU test of the all tier, against FEBio develop; see the table of milestones), and for M3, runs on the public project 152 input are described in [beams.md](beams.md) ("Robustness") and [linear_solve.md](linear_solve.md#lazy-analysis-and-the-neighbour-pattern) (timings). Where the code differs from FEBio is collected in [deviations.md](deviations.md), and what runs here and is not in FEBio in [beyond_febio.md](beyond_febio.md).

**December 6, 2026.** Built for the TPVR device work: gradients through relative conditions declared in a later step; load curves on a beam's section constants, a release factor and a round wire with gradients on the `invariant-beam`; a static step after a dynamic one for beams (its gradients checked on a truss case); mass damping on a beam part (FEBio stops on it, so this one has no FEBio reference); the three-field solid's augmented Lagrangian; `seg_up` above 0 on the edge contact; and friction on the edge contact (`fric_coeff`, FEBio-Warp only). Each of the others against FEBio ([beams.md](beams.md), [elements.md](elements.md), [contact.md](contact.md), [deviations.md](deviations.md) row 14m).

**Status, December 3, 2026.** Every package has a first implementation on `main`: W10 (the three-field solid in its penalty form, penta6, the tri3 shell), W11 and the per-element axes of W12 are built since November 30. Built outside the packages since then: FEBio's beam and a beam with gradients, linear constraints, the rigid wall, rigid bodies with open components, tied contact, sliding contact with friction, material history with its gradients, and a uniaxial superelastic law on trusses and beams. For milestone M3, runs on the public project 152 input are described in [beams.md](beams.md) ("Robustness") and [linear_solve.md](linear_solve.md#lazy-analysis-and-the-neighbour-pattern) (timings). The table of states below is updated where a row changed.

**How to read it.** Section 1 is the shape of the plan as first proposed. Section 2 is the short list that was to be agreed first. Section 3 is the work packages, the state of each, and what remains. Section 4 has the decisions of the plan itself, and section 6 the milestones.

## 1. The shape

The notes in italics give the state on December 3, 2026.

```mermaid
flowchart TB
    subgraph s0["Stage 0: agree the spine (serial)"]
        a["A. Model and I/O<br/><i>on main</i>"]
        b["B. Contract v0<br/>unknowns, terms,<br/>State, sign<br/><i>template on main,<br/>to be agreed</i>"]
        c["C. Comparison runner<br/><i>suite problems<br/>against stored values;<br/>field comparison<br/>not built</i>"]
    end

    subgraph s1["Stage 1: work packages"]
        valve["<b>Valve lane</b><br/>W2 Truss domain <i>built</i><br/>W4 Spring domain <i>template</i>"]
        dyn["<b>Dynamics lane</b><br/>W1 Small loads <i>built</i><br/>W3 Dynamics, mass damping<br/><i>template</i><br/>W9 Steps and activation<br/><i>template</i>"]
        sol["<b>Solver lane</b><br/>W6 Linear solve <i>template</i><br/>W13 Line search,<br/>quasi-Newton <i>built</i>"]
        con["<b>Contact lane</b><br/>W5 Contact as a term <i>template</i>"]
        sup["<b>Support</b><br/>W7 Output registry <i>template</i><br/>W12 Material items<br/><i>built</i>"]
        dev["<b>Device lane</b><br/>W10 Three-field, wedge,<br/>tri3 shell <i>built</i><br/>W11 Normal displacement <i>built</i>"]
        ad["<b>Gradient lane</b><br/>W8 Sensitivity over steps<br/><i>template</i>"]
        valve ~~~ sol ~~~ sup
        dyn ~~~ con ~~~ dev
    end

    subgraph s2["Stage 2: milestones (integration)"]
        m1(["M1 Valve patch<br/>quad4 shells, trusses,<br/>pressure, damping,<br/>self-contact<br/><i>needs W2, W3, W5, W6</i>"])
        m2(["M2 Open mitral input<br/><i>needs M1, W4, W7, W12;<br/>runs, agrees with FEBio</i>"])
        m3(["M3 Open TPVR input<br/><i>needs W9, W10, W11;<br/>runs of project 152<br/>in beams.md</i>"])
        m4(["M4 Gradient of a<br/>closure measure<br/><i>needs M1, W8;<br/>done on the M2 input</i>"])
        m5(["M5 Open clip input,<br/>first stage<br/><i>runs; held by a<br/>test, on a GPU</i>"])
    end

    s0 --> s1
    s1 --> s2
    m1 --> m2
    m1 --> m4
    m4 ~~~ m3
    m2 --> m5
```

## 2. Stage 0: the spine

Three things every work package depends on. They were the serial part of the plan, and the most useful review time is still spent here.

| | What | Where it is | What is asked |
| --- | --- | --- | --- |
| A | The model and the reader | On `main` (pull request 5), [model.md](model.md) | Done as a first implementation; review continues on the note's decision points |
| B | Contract v0: unknowns numbered by (node, variable) in 3x3 blocks; constrained components masked; one `Term` contract for domains, loads and contact; FEBio's residual sign; State apart from the model | On `main` as a template (pull request 6), [run_path.md](run_path.md), [decisions R1 to R3](run_path.md#12-decision-points) | A yes, a no, or a change on each of the four. Once given, the contract is frozen as v0 and packages build against it |
| C | A comparison runner: run a FEBio test suite input in FEBio-Warp and compare with the plot file of a pinned FEBio build | In part: suite problems are compared with the values the suite stores (60 on December 2, 2026; `tests/test_febio_suite.py`). Fields are compared with FEBio's plot file for suite `co62` and the small output cases (`tests/test_valve_outputs.py`; [output.md](output.md) decision O1); a general runner is not built, and the suite stores no plot file | Agreement on plot file or added log data, and on the pinned build |

B is the one that matters most. The packages were built against the template before its four choices were answered, so a change to the numbering or to the term contract now means one migration across all of them. That is why an answer is still asked for.

C does not depend on B, and every package's definition of done uses it. In its general form it is still the most useful piece of code not yet built.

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
| W11 | `normal displacement` (built November 30) | [constraints.md](constraints.md) | `constraints/` | B | `bk_normal_displacement_tube` | none |
| W12 | Material items: `tangent_scale`, per-element axes | [materials.md](materials.md) | `materials/` | The material layer on `main` | Coverage report no longer lists them on the open inputs | none |
| W13 | Line search and quasi-Newton | [linear_solve.md](linear_solve.md) | `solvers/nonlinear/` | W5, W6 | Iteration counts of suite problems with `max_ups` 10 | L6 |

### State of the packages, November 30, 2026, with the rows changed since brought up to date December 3

"Done when" is the column of the table above. A row with no ID was not a package of the first version.

| ID | Built | Of its "done when" | Still to do |
| --- | --- | --- | --- |
| W1 | `nodal_load`, `nodal_force`, constant body force (`const`, `body force`); load curves on mass damping `C` and contact `kc`; the four extend modes of a load curve; body loads on an element set as FEBio applies them | Used by `bt01`, `di03`, `dy16`; `dy01`, `dy02`, `dy17`, `sh10`, `sh32`, `sh34` | A body force that varies in space |
| W2 | Truss domain with mass: the linear law, regular, tension-only and smooth tension-only; an Ogden law for chordae, which FEBio does not have ([beyond_febio.md](beyond_febio.md)); rest lengths and anchors as parameters; the axial force as an output | `bt01`, `dy16`, `dy17`; `vl_fold_truss_chords` | Decisions C12 to C14 of [trusses_and_springs.md](trusses_and_springs.md#13-trusses-for-chordae-what-is-next) |
| W3 | One implicit dynamic step series, FEBio's time stepper, mass damping; alpha_f below 1 since December 2 ([dynamics.md](dynamics.md), section 12) | `dy07`, `sh58`, `bk_mass_damping`, `dy01`, `dy02`, `dy17`, `sh32`, `sh34`, `bk_tet4_mass_damping`, `dy10`, `dy11`, `dy13`, `dy14` and the nine `rhoi` inputs of `generate_alpha_f.py` | Gradients at alpha_f = 1/2 |
| W4 | Spring domain | `di01` to `di03`, `ch_chord_slack_tension` | `di04`, whose curves use `smooth` interpolation |
| W5 | The contact potential as a term, FEBio's form and a smooth form | `co62`, `bk_contact_potential_patch`, `sh_self_contact_fold`, and the open mitral closure | A step cut on a facet crossing. Element-pair `w_tol` is built since November 30 |
| W6 | Sparse LU on the host, cuDSS on the device (the `gpu` extra; the default on a GPU), also with a pattern that only grows and factors reused across solves | Measured on plates, on the mitral closure and on the public FINESSE inputs | The measurements on `sh11` as listed; preconditioners; the transpose solve and a symmetric factorization |
| W7 | A first registry of plot variables, read by the plot file writer, the VTKHDF writer and the coverage report; the plot variables and the log data the open mitral closure input requests ([output.md](output.md)) | Each plot variable against a FEBio plot file and the log data against FEBio's files on a small case with the closure's Output section; suite `co62`; the closure's log files | Decisions O1 to O4; streaming; Lagrange strain of tet4; variables that need a value not held yet (strain energy density, contact traction) |
| W8 | A reverse sweep over the steps of a dynamic run, with self-contact, and across the boundary between analysis steps | Against finite differences on small cases and through the mitral closure | The radii and the exponent of the contact potential; the mass. Material history is built since December 2 |
| W9 | The steps of a model run in sequence, each with its own `Control` and with its conditions, loads and interfaces acting while it runs ([steps.md](steps.md)) | `ms01`, `ms02`, `ms03`, `ms05`, with FEBio's time steps and iterations; three generated two-step inputs against FEBio | Initial conditions by step; a `sliding-elastic` interface declared in a later step. A static step after a dynamic one is built since December 2 |
| W10 | The three-field solid on hex8 and penta6 in its penalty form, penta6, the tri3 shell ([elements.md](elements.md), section 6) | `bk_three_field_penalty`, `bk_three_field_wedges`, `bk_penta6_block`, `bk_penta6_dynamic`, `sh_tri3_patch`, `sh_tri3_dynamic` against FEBio; the augmented Lagrangian on `bk_hgo_three_field` since December 6, 2026 | Gradients through the augmented Lagrangian |
| W11 | `normal displacement`, with `relative` and a gradient to `scale` ([constraints.md](constraints.md)) | `bk_normal_displacement_tube` against FEBio | `surface_hint` other than 0 |
| W12 | `tangent_scale` as the Newton tangent of isotropic Lee-Sacks, beside the exact tangent ([materials.md](materials.md), T14 as built) | The shell patch with `tangent_scale` 2 takes FEBio's iterations step by step; material axes per element (`bk_hgo_element_axes`) | A mixture's axes per element |
| W13 | FEBio's line search; FEBio's BFGS and Broyden strategies as the choice `nonlinear="input"`, the default since December 1, 2026 | Iteration counts observed equal to FEBio's on the suite problems that use full Newton and, with FEBio's value in every area, on 16 of the 18 that FEBio ran with BFGS ([linear_solve.md](linear_solve.md), section 6) | The default material tangent (decision L6; the strategy was taken December 1, 2026) |
| (none) | Shape enforcement: `sliding-elastic` with tension against a fixed rigid target, `slide-line`, prescribed values per node from a map, a fixed rigid body as geometry | Seven small FEBio references; the three public FINESSE inputs against FEBio | Friction, augmented Lagrangian; the failed steps on the largest input (shape_enforcement.md F7) |
| (none) | `sliding-elastic` between two deformable bodies, penalty form without friction: forces on both surfaces, FEBio's stiffness, two passes, `auto_penalty`, `tension` 0 or 1 ([contact.md](contact.md#sliding-elastic-between-two-deformable-bodies)) | Suite `co07` and `co41` against their stored values; three small cases against FEBio 4.13.0 (`tests/test_sliding_pair.py`) | Augmented Lagrangian; shell bottoms and `auto_penalty` on shells (suite `co51`); a search structure for a moving secondary |
| (none) | Friction of `sliding-elastic` in its penalty form: stick and slip, `slip_tol`, `knmult` ([contact.md](contact.md#friction)) | Suite `co47` against its stored values and FEBio's log; three small cases against FEBio 4.13.0 | Augmented Lagrangian (suite `co48`, `co44`) |
| (none) | Rigid parts that the input fixes or moves (`rigid_fixed`, `rigid_displacement`, `rigid_rotation`, a revolute joint with a prescribed rotation), read as geometry ([constraints.md](constraints.md)) | Four small cases against FEBio (`tests/test_rigid_moved.py`); the prescribed motion of the three clip parts against FEBio's plot file of `Dilation_Mitral.feb` | Joints under load. Rigid bodies with open components are built since December 2 ([rigid_bodies.md](rigid_bodies.md), section 13) |
| (none) | Sticky contact in its penalty form, with `snap_tol` and release by `max_traction`, its primary on a deformable body or on a rigid body the input moves ([contact.md](contact.md#sticky-contact-penalty-form)) | Six small cases against FEBio 4.13.0 (`tests/test_sticky.py`); suite `co42` with its rigid body held | The augmented Lagrangian form and gradients (not planned); suite `sh30` and `sh31` |
| (none) | The anchored-point term, with `sticky` and `tied-node-on-facet` as its settings; tied contact, node on facet, in its penalty form with `max_distance`, `special` and `offset_shells` ([contact.md](contact.md#the-anchored-point-term)) | Suite `co26` against its stored values; six small cases against FEBio 4.13.0 (`tests/test_tied.py`) | Augmented Lagrangian; `node_reloc`. `tied-elastic` is the next row; gradients with the anchors held are built since December 3 ([sensitivity.md](sensitivity.md)) |
| (none) | `tied-elastic` in its penalty form: one or two passes, both forms of FEBio's stiffness, declared in a step ([contact.md](contact.md#tied-elastic-contact)) | Four small cases against FEBio 4.13.0 (`tests/test_tied_elastic.py`) | Augmented Lagrangian; `auto_penalty`; suite `co52` and `co53`, which also need rigid bodies with unknowns |
| C | On November 29: 31 suite problems against the suite's stored step count, iteration count and solution norm; `tools/suite_scoreboard.py` runs all 37 that the coverage report accepts | | A general runner for fields against the plot file of a pinned FEBio build (done for suite `co62` and the small output cases) |

### What remains

- **No code yet:** joints (connectors) under load, the augmented Lagrangian forms of contact and the three-dimensional nitinol law on solids.
- **In part:** the general comparison runner (C), and the "still to do" column of the table above.
- **Waiting for an answer:** the four choices of contract v0 (B), decision P1 below, and the pinned FEBio build (P5); the default nonlinear strategy and the default material tangent (L6) were taken December 1, 2026. [open_questions.md](open_questions.md) lists these with who is asked.
- **Review:** every first implementation is open for review and for a second pair of hands. None is settled.

### Where packages would collide

| Shared place | Packages | How to avoid it |
| --- | --- | --- |
| `select_domain`, `select_load` and `build_system` in `analysis/steps.py` | Every package that adds a term | Decision P1 below, which is open. With a registry a new term would register itself and not edit a shared function; until it is answered, a new term adds its own branch and touches no other |
| `analysis/steps.py` (`run`) | W3, W9 | W9 after W3, as was done |
| `solvers/nonlinear/newton.py` | W3 (time integration), W5 (step limit), W13 | W3 first; W5 adds its rule through a hook the term provides; W13 last |
| `State` | W3 (velocity, acceleration), W8 (history, stored pairs) | W3 defines the layout as part of decision D2 |
| The coverage report | Every package | Each package only adds its own names |

## 4. Decision points of the plan itself

### P1, the first open question: how a new term enters the system

**State: open. Work continues with option (a) in the meantime.** This is the one statement of the question; [open_questions.md](open_questions.md#4-decisions-for-reviewers), [run_path.md](run_path.md#9-points-for-review) and [remaining_areas.md](remaining_areas.md#5-decisions-by-who-is-best-placed-to-make-them) link here.

> **Open question for the FEBio and Warp teams: how should a new term enter the system?** Today every new domain, load, interface or constraint is added by editing `select_domain`, `select_load` or `build_system` in `analysis/steps.py`, together with its entry in the coverage functions beside them. FEBio registers each class under its type string and creates it through a factory. Would a registry keyed by FEBio's type names, where a term registers its own builder, be the structure you would choose here, and is there a Warp or Newton convention it should follow? Work continues the current way in the meantime, and a change would be one migration.

What the two factual sentences rest on, as read on November 28, 2026:

- **This code** (`analysis/steps.py` on `main`). `select_domain` is one function with a branch per kind of part. `select_load` has a branch per load type, and `mass damping` is taken apart from it in `build_system`. Contact interfaces, the springs of the Discrete section and the `slide-line` constraint are each a branch of `build_system`. The coverage report has its own functions per family (`domain_support`, `load_support`, `contact_support` and others). One small table keyed by FEBio's type name is already there: `LOADS`, which the coverage report reads.
- **FEBio** (source at `e4df3f8`; our reading of the source, not a statement from the FEBio team). `REGISTER_FECORE_CLASS(theClass, "type")` in `FECore/FECoreKernel.h` makes a factory object that records the class's super-class ID and type string and adds itself to the kernel; `FECoreKernel::Create(superClassID, type, model)` finds the factory and creates the object. The registrations of a module are written in one function, for example `FEBioMech::InitModule` in `FEBioMech/FEBioMechModule.cpp`, and not in each class's own file. A domain whose type the input does not name is one step further: `FESolidDomainFactory::CreateDomain` chooses the type string from the element and the material class, then creates it through the same registry.

So two forms of option (b) can be told apart, and we do not know which a reviewer would prefer: a registry each term's module adds itself to, or one list per package in FEBio's manner. Either would replace the branches named above. What a migration would touch now that several analysis steps are built is set out in [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch).

### The decisions

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| P1 | How a new term enters the system | (a) Each package edits `select_domain` or `build_system`. (b) A registry keyed by FEBio's type names, where a package registers its own builder | **Open, and the first question of the plan** (stated above). The plan leaned to (b), since it would let packages land in any order without conflicts and resembles how FEBio registers classes. Work continues with (a) until it is answered | Steve, Jeff, Warp team |
| P2 | Whether contract v0 is frozen before its review is complete | (a) Wait. (b) Freeze provisionally on the four choices, with one planned migration if review changes them | (b). In practice the packages were built against the template on `main`; the four choices are not yet answered, so v0 is not formally frozen | Steve, MJ |
| P3 | How a package is tracked | (a) A pull request per package from the start. (b) A table on this page, with coordination where the team already talks; a draft pull request opened only when a package has code | Decided November 27: (b), without long-lived drafts. Notes hold the plan, and code comes as short-lived pull requests against `main`. The README table links each area to its note and its decisions, and the state table of section 3 says what is built | MJ |
| P4 | The reference tier and the faster tier | (a) Every package delivers the reference tier first (double precision, matches FEBio). (b) Some packages go straight to GPU performance | (a), except W6, whose purpose is performance | Team |
| P5 | Who needs a GPU and a pinned FEBio build | W6 needs a GPU. C and every "done when" need the pinned FEBio build, with Pardiso for the non-symmetric inputs | GPU: settled for testing. Every package runs its tests on a GPU as well as on CPU ([CONTRIBUTING](../../CONTRIBUTING.md#writing-and-running-tests)); a workstation GPU is used for this, and the GPU runner in CI is started by hand only, because it is billed. The pinned FEBio build is still to settle | MJ, Steve |

## 5. Picking up a package

[CONTRIBUTING](../../CONTRIBUTING.md) says how work is contributed: a branch from `main`, a short-lived pull request, and the full test tier on CPU and on a GPU before a merge. For a package of this page, read its note first and check that the decisions listed for it in section 3 have an answer.

Done means: the named suite problems agree with FEBio; the tangent agrees with finite differences of the residual; a gradient check passes for every parameter the term exposes; the tests take their device from `tests/support.py` and pass on CPU and on a GPU; the coverage report and the note are updated.

## 6. Stage 2: milestones

| | Milestone | Needs | Input |
| --- | --- | --- | --- |
| M1 | A quad4 leaflet patch with truss chordae, pressure, mass damping and self-contact | W2, W3, W5, W6 | Made in small on November 29: `vl_fold_truss_chords`, which agrees with FEBio ([trusses_and_springs.md](trusses_and_springs.md), section 13). The closure is driven by a prescribed motion with 1 kPa of pressure; a patch closed by full pressure is not made |
| M2 | The open mitral input | M1, W4, W7, W12; W13 to match its step sequence | Project 134, `P2Prolapse_Mitral.feb`. Runs and agrees with FEBio; its requested outputs (W7) are written since November 29 ([output.md](output.md)). W12 (`tangent_scale`) and W13 are built as options since; with them the step and iteration counts of the closure are of the same order as FEBio's and not the same ([linear_solve.md](linear_solve.md), section 6) |
| M3 | An open TPVR input | W3, W5, W9, W10, W11, W12, a non-symmetric solve | Project 152; runs on the public project 152 input are described in [beams.md](beams.md) ("Robustness") and [linear_solve.md](linear_solve.md#lazy-analysis-and-the-neighbour-pattern) (timings) |
| M4 | The gradient of a closure measure with respect to chord cross-sectional area | M1, W8 | The M1 input. Done on the M2 input, with respect to the rest length and force curve of every chord spring |
| M5 | The open clip input, first stage | W9, and the packages to add of section 3 | Project 134, `Dilation_Mitral.feb`, against a FEBio 4.13.0 run. Runs to the end since November 29, with the joints read as the motion they prescribe; nothing attaches, as in FEBio's run of the file as published. The input is not stored here. `tests/test_model_repository.py`, class `Project134`, runs it on the preset of this code and compares it with FEBio develop at `a2a2bdac` (`references/model_repository/project_134_Dilation_Mitral.json`): the displacement (median difference at 248 nodes within 0.5 percent of the largest, the largest displacement and the root mean square within 0.5 and 1 percent), the 95th percentiles of the leaflet's first principal stress and strain within 1 percent, and the contact area, which the two contact models count differently and is held to a ratio. It is in the all tier, on a GPU with cuDSS only, and is skipped without the input ([valve_workflow.md](valve_workflow.md#7-what-was-run-for-this-note)) |

M2 and M4 are the first results that show what FEBio-Warp adds: a valve problem on the GPU, and a gradient FEBio does not provide.

## 7. What is not in this plan

Sliding contact with friction against a fixed rigid target (between two bodies that move it is built, [contact.md](contact.md#friction)), and the three-dimensional superelastic nitinol law on solids (the uniaxial law on trusses and beams is built: [nitinol.md](nitinol.md)). Each has a reserved place in the notes and no package yet. FEBio's elastic beam, `linear-beam`, was on this list until November 30, 2026: static and dynamic steps are built ([beams.md](beams.md)). Rigid bodies, joints and sticky contact were on this list until November 28, since the open clip input needs them. Rigid parts that the input moves and sticky contact in its penalty form are built since (section 3); tied contact and rigid bodies with open components are built since December 2 ([contact.md](contact.md#tied-contact-node-on-facet-penalty-form), [rigid_bodies.md](rigid_bodies.md)); joints under load are proposed in [valve_workflow.md](valve_workflow.md#6-a-proposed-order) and have no code.
