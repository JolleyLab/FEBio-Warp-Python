# Superelastic nitinol: a material with history, built around the gradients

Design note, December 2, 2026 (v0.3). Written as a design before any constitutive code, and nothing here is settled. On `main` since December 3 (section 8): history at the integration points, its gradients, the uniaxial law on trusses, and beams with a superelastic fiber section. Not started: the three-dimensional law on solids. It continues "Nitinol at two levels" of [materials.md](materials.md) and "A gradient through material history: not explored" of [sensitivity.md](sensitivity.md), section 5.

**What changed from v0.2.** MJ, December 2, 2026: document the choices so that everyone can review them, do what makes sense for a first version, outline how it can be made more advanced, and go ahead with a first implementation. Section 9 now records each proposal as the choice taken for the first version, open to review; section 9.1 is the outline of what could come after; the first implementation is stage 1 of section 8, in a pull request of its own.

**What changed from v0.1.** No commercial code is available to the project, so no reference solution from one is expected. Section 7 is rewritten: which label a piece carries, verification from first principles, and what was found in the open (exact solutions, benchmarks, data, constants, codes). Stages 5 to 8, decision NT10 and section 10 follow it.

**Scope.** What a superelastic law for device frames has to give the applications, which law, what the code lacks for it (history at solid integration points), how a run with history is differentiated, and the order of small pieces to build. The centre is section 5: one adjoint for a path-dependent run that treats every parameter alike.

**What this rests on.** The code on `main` at `40ccdd9`: `materials/models/nitinol.py`, `materials/uniaxial.py`, `sensitivity/`, `assembly/system.py`, `elements/brick_domain.py`, `elements/beam_domain.py`. FEBio 4.13.0 at `e4df3f8`: no source file mentions superelastic, shape memory or nitinol (searched again for this note). The papers of section 11, each checked through OpenAlex; their equations have not yet been transcribed, as `nitinol.py` already says of its own.

## 1. Summary

- **The use that matters most** is a deployment that samples the vessel: the deployed shape of a frame, seen in an image, carries information about vessel properties that are not known. The gradient wanted is of deployment outputs with respect to the vessel's material parameters and prestretch, through a run in which the frame is superelastic and in contact with the vessel. The nitinol constants are known inputs there.
- **That gradient still needs the history of the frame in the adjoint.** A change of a vessel parameter changes the displacements of every step of the release, and through them the internal variables of the frame. So there is no shortcut by parameter kind; there is one by path (next but one point).
- **One mechanism serves all three uses.** The reverse sweep over steps gains an adjoint of the internal variables, carried from step n+1 to n. It costs one more reverse pass of the tape per step and no further solve. Vessel parameters, prestretch, loads and nitinol constants then come out of the same sweep at once. Frame shape needs one thing more that is not about history: reference coordinates of solids as a parameter array.
- **A cheaper route exists when the release is monotonic**: the static adjoint at the final state, with the history of the frame committed at the end of the crimp. It needs forward history only, and a test of the forward run says whether it holds (section 5.6). It serves use (a) for a single deployment and not shape, nitinol constants or a pressure cycle.
- **The foundation is missing, not the law.** No element runs a material with history today. The first pieces are history at hex8 integration points and its adjoint, proven on FEBio's `viscoelastic`, which FEBio can verify, before any superelastic law is written.
- **No FEBio equivalent, and no commercial code.** Verification is from first principles and from what is published in the open (section 7). With what was found, the law at a point can reach "verified against exact solutions of the published law"; the frame in contact and every gradient stay "unverified: no FEBio equivalent", with their consistency checks named. Each piece gets a row in [beyond_febio.md](beyond_febio.md) with its code.

## 2. What the applications need, and what the effective-modulus model cannot give

| Need | What in the law gives it | Level 1 (elastic, a step in E at release) |
| --- | --- | --- |
| Crimp into a catheter without yielding the model | The loading plateau: strain grows at nearly constant stress | No plateau: crimp stresses are those of a linear solid at 4e7 kPa, and mean nothing |
| Radial force on the vessel after release | The unloading plateau, lower than the loading one (hysteresis) | One modulus for the release, 0.75 E in the open inputs: a calibrated stand-in |
| The deployed shape | Where the frame's force against diameter meets the vessel's | A linear frame against the vessel. On a plateau the force is nearly independent of diameter, so the deployed diameter follows the vessel far more than with a linear frame |
| Resistance to a pressure change or to compression after deployment | Reloading from the unloading plateau is elastic, much stiffer than the plateau | The same modulus as for the release |
| Strains for fatigue (mean and amplitude over a cycle) | Transformation strain localized at the bends of a strut | Wrong distribution: elastic bending |

**For use (a), what the inferred vessel properties are sensitive to.** The vessel sees the force of the frame on its unloading branch. So, in order:

| Feature of the law | Effect on the inferred vessel stiffness |
| --- | --- |
| Level and slope of the unloading plateau (`s_MA_s`, `s_MA_f`) | First order: it is the force the vessel is tested with. An error of 10 percent in the plateau is about an error of 10 percent in a stiffness scale |
| Temperature of the constants | The same thing: plateau stresses rise with temperature, so constants must be those at body temperature. The model can stay isothermal |
| How far the crimp transformed the material (`eps_L`, the loading plateau, the crimp diameter), where transformation was partial | Second order: in the laws below the unloading branch of a partly transformed point depends on the martensite fraction reached |
| Austenite modulus | Matters where the frame recovers almost fully (little oversizing): the force is then elastic and sensitive to the diameter |
| Tension-compression asymmetry | Moderate: struts bend, so half of each section is in compression |
| Level of the loading plateau, as such; martensite modulus; width of the hysteresis | Little or none for one deployment. The loading plateau and the elastic reloading stiffness matter once a pressure change is an observation (section 6) |

So for use (a) the unloading plateau at body temperature is the number to get right and to ask for (section 10), and a law with one modulus and symmetric plateaus is already informative.

## 3. Candidate laws

The model proposed is that of Auricchio, Taylor and Lubliner (1997) and Auricchio and Taylor (1997): one scalar internal variable, the martensite fraction, driven by stress between start and finish values, with linear or exponential kinetic rules, a pressure-dependent loading function for asymmetry, and transformation strain along the stress deviator. It is the basis of the built-in superelastic material of Abaqus, by that code's manual as found by search and by Aycock, Rebelo and Craven (2024), who give exact solutions for it; that matters here only because those exact solutions then apply to this law (section 7.3). No commercial code is available to the project.

| Form | Source | State per point | Cost | Elements here that could carry it |
| --- | --- | --- | --- | --- |
| Uniaxial, small strain on the logarithmic stretch | Auricchio and Sacco (1997, one-dimensional); the placeholder in `nitinol.py` is of this kind | 2 numbers (fraction, stress at the last branch change) | Closed-form update for linear kinetics, as the placeholder has: no local iteration | Trusses (`linear-truss` domain; the truss law is already Kirchhoff stress on ln(lambda)). Refused today by `require_no_history` |
| Uniaxial, at the fibers of a beam section | Auricchio and Sacco (1997, beam) | 2 per fiber; tens of fibers per section point | Cheap per fiber. But FEBio's `linear-beam` has no section integration (its material is linear in the resultants), so a fiber section is an addition past FEBio, and the beam has no gradients yet ([beams.md](beams.md), section 6, decision BM2) | `linear-beam`, after two additions |
| Three-dimensional, small-strain law evaluated on the logarithmic strain of F | Auricchio and Taylor (1997); Auricchio, Taylor and Lubliner (1997) | The fraction and, if the transformation direction is stored, a symmetric tensor: 1 to 7 numbers | A return map per point. Expected to reduce to one scalar equation for linear kinetics; to be confirmed when the equations are transcribed. A 6x6 consistent tangent | hex8 (`brick_domain`, which has per-point arrays since the prestrain constraints). tet4 runs through `warp.fem` (`fem_domain`, "no per-point history") and needs point data there or a dedicated kernel |
| Three-dimensional with a tensor internal variable | Souza, Mamiya and Zouain (1998); Auricchio and Petrini (2004) | 6 numbers | A constrained local problem (a norm bound on the transformation strain) | Not proposed: named because published results and other codes use it |

Readings.

- **The open device inputs are solids** (tet4 frames, [remaining_areas.md](remaining_areas.md)), so use (a) on public examples needs the three-dimensional form. Solids at small strain and large rotation need double precision ([materials.md](materials.md), "Single precision"), which the reference tier has.
- **The uniaxial form is the cheap carrier of the ideas**: history in an element, commit and rollback, the active set in the adjoint. A truss has no bending, so it is not a frame model; it is where the mechanism is proven with a superelastic law before the solid one.
- **A wire frame as beams** is two additions away and is a decision (NT4), not a stage.

Simplifications of the placeholder to remove in this order, unchanged from `nitinol.py`: equal moduli of austenite and martensite; symmetric tension and compression; isothermal; small strain.

## 4. The foundation that is missing: history at integration points

What exists and what does not.

| Piece | State |
| --- | --- |
| The contract of a law with history: `update(strain, p, committed) -> (stress, tangent, trial)`, a pure function, trial swapped in on convergence | In `materials/uniaxial.py`, with a kernel over a batch of fibers and a host loop (`integrate`) that commits after every step |
| A gradient through a strain history at one fiber | Tested (`tests/test_material_architecture.py`, `test_gradient_through_superelastic_history`): the tape over a few updates against central differences. No solve is involved |
| `Term.commit` and `Term.rollback`, called by the run on a converged and on a rejected step | Called, and empty for every domain ("No history yet"). Sticky contact and the beam use them for their own state |
| History in an element | The beam only: rotations and curvature at its integration points, held by the domain, which depend on the iterates. Its material has none. Trusses and springs refuse a law with history |
| History at solid integration points | Not built. The brick domain has one array per integration point for the prestrain (`use_point_geometry`), which is the layout history would take |
| History in a State | Not there: a State holds u, v, a. The restart record can carry a term's history as host arrays (`Term.restart_data`) |
| History in the adjoint and in the forward sensitivities | Not built; both say so |

Proposed, as the general piece:

- **Where it lives.** Two device arrays per domain with history, committed and trial, one row per integration point (or per fiber), of the model's state vector. The converged State carries a reference to the committed array of each such term, so that a State can be evaluated again on its own: the reverse sweep, a restart and `equilibrate` all need that (this is decision BM1 of the beam note, answered (b) for materials).
- **Within a time step** every residual evaluation calls the update from the same committed array and writes the trial array. Nothing is updated in place. On convergence the arrays are swapped and the State takes the new committed one; on a cut step the trial is dropped. An augmentation ([prestrain_constraints.md](prestrain_constraints.md)) iterates again from the same committed array.
- **The solid contract** is the solid model's with two arguments more: `stress_and_tangent(F, g, p, committed) -> (stress, tangent, trial)`, built at compile time like a mixture, so viscoelasticity and damage can wrap any solid model and nitinol is a model of its own.
- **Outputs** from the committed array (the martensite fraction; the strain for fatigue) go to this package's own files, since FEBio has no name for them.

## 5. The adjoint of a path-dependent run

### 5.1 Equations

Step n has two parts: equilibrium for the displacements u_n, and the update of the internal variables q_n at the converged displacements. With s_{n-1} = (u, v, a) of the state before and p every parameter array of the system:

    R_n(u_n; q_{n-1}, s_{n-1}, p) = 0
    q_n = Q_n(u_n; q_{n-1}, p)

The residual reads q_{n-1} and not q_n, because the update solves the local problem inside itself: the stress it returns is a function of the strain of the step and the committed state. For an output J of the stored states (their u and q), with u_bar and q_bar the sensitivities of J accumulated so far, the sweep from the last step to the first is:

    g_n          = u_bar_n + (dQ_n/du_n)^T q_bar_n                    what the history of this step passes to its displacements
    K_n^T lam_n  = g_n                                                one transpose solve; K_n = -dR_n/du_n
    dJ/dp       += lam_n . dR_n/dp + q_bar_n . dQ_n/dp
    q_bar_{n-1}  = dJ/dq_{n-1} + (dR_n/dq_{n-1})^T lam_n + (dQ_n/dq_{n-1})^T q_bar_n
    u_bar_{n-1}  = dJ/du_{n-1} + what v_n and a_n pass back           as in the sweep that exists

K_n is the exact tangent of the step with the consistent tangent of the update in it (5.4). Without history the q lines vanish and this is `run_gradient` as it is. This is the discrete adjoint for transient problems with internal variables of Michaleris, Tortorelli and Vidal (1994).

A static step no longer cuts the sweep: today a state of a static step "reads nothing of the state before it"; with history it reads q_{n-1}, and q_bar is what passes through.

### 5.2 In Warp

One `wp.Tape` per step over the forward kernels, as now; the material kernel writes the stress (which the residual reads) and the trial state. The tape is run backward twice:

```mermaid
flowchart TB
    rec["Record step n on a tape:<br/>kinematics, update (stress and trial history), residual"]
    rec --> p1["Reverse pass 1, seeded with q_bar_n at the trial history:<br/>gives (dQ/du)^T q_bar, (dQ/dq)^T q_bar, q_bar . dQ/dp"]
    p1 --> solve["K_n^T lam_n = u_bar_n + (dQ/du)^T q_bar_n"]
    solve --> p2["Reverse pass 2, seeded with lam_n at the residual:<br/>gives lam . dR/dp, (dR/dq)^T lam, and what passes to s_(n-1)"]
    p2 --> acc["Add to dJ/dp; q_bar and u_bar of step n-1"]
    acc --> rec
```

Per step: the one transpose solve of today and two reverse passes in place of one. The Newton iterations are still not recorded, and `linearize` is still never taped.

### 5.3 Every parameter the same way, and what each kind needs in addition

The sweep returns dJ/dp for every array of `System.parameters()` in one pass, whatever part it belongs to.

| Parameter | Use | What it needs beyond the sweep with history |
| --- | --- | --- |
| Material parameters of the vessel (or of any other part) | (a) | Nothing. They are parameter arrays today, with gradients through a dynamic run with smooth contact. The sweep must still carry the frame's q_bar: the vessel acts on the frame's history through the displacements of every step |
| Prestretch of the vessel (F0 of a prestrain material, the ramp) | (a) | Nothing: F0 is a geometry field that carries gradients today. With a prestrain constraint the gradient is at the converged prestrain, as [prestrain_constraints.md](prestrain_constraints.md) states |
| Loads, `kc`, crimp depth (`scale` of `normal displacement`) | all | Nothing |
| Nitinol constants | (c) | Nothing: they are the parameter vector of the frame's material, and `dQ/dp` and `dR/dp` come out of the two passes. The cost is care at the corners (5.5), since a constant moves the transformation surfaces themselves |
| Reference coordinates of the frame | (b) | A piece of its own, below |
| Strut dimensions, wire radius | (b) | For solids: a map from the dimensions to reference coordinates (a morph of the mesh), recorded on the tape in front of the run. For trusses: the area, a parameter today. For beams: section properties as parameters, which the beam does not expose |

**Shape, as it stands today.** For trusses, the anchor position (`reference_position`), the rest length and the area are parameter arrays with gradients, also in the forward sensitivities. For solids and shells the reference coordinates are not parameters ([sensitivity.md](sensitivity.md), section 9, "Shape gradients: reserved"), though the brick kernels read `X` on the device at every evaluation. The beam has no gradient at all. What shape of a solid frame needs: `X` of the domain as a parameter array with a gradient; the mass and a body force following it; the contact points and reference weights of the smooth form following it; and a check of dR/dX against differences. None of that depends on history: once `X` is a parameter the sweep of 5.1 differentiates it like any other. It can be built before or after the history, and is not on the path to use (a).

### 5.4 What makes the law differentiable in Warp

- **An exact consistent tangent.** The tangent the update returns must be the derivative of its stress with respect to the strain of the step at the committed state, local solve included (Simo and Taylor 1985). The adjoint is wrong with anything else ([sensitivity.md](sensitivity.md), decision S2). It is checked three ways that exist: against differences at the point, with `check_tangent` on a run, and against the tape (`tangent_by_tape`).
- **No iteration on the tape.** Where the local problem has a closed form (linear kinetics, as the placeholder), write the closed form. Where it needs an iteration, the iteration runs in a function the tape does not follow, and the update gets a custom adjoint from the implicit function theorem at the converged local state, as `materials/spectral.py` does for principal stretches. This also keeps to the rule found with the fiber energy: a sum carried through a loop of more than 16 passes in a `wp.func` has no correct adjoint, because only loops of up to 16 passes are unrolled.
- **Branches by `wp.where` on candidates**, with the denominators of branches not taken replaced by 1, and the new state built with a constructor and never by writing a component of the committed one. Both are in `nitinol.py`, each from a wrong gradient that was found.
- **The transformation surfaces: active set held at the converged state.** Which branch a point is on (elastic, forward, reverse, saturated) is decided by the forward update and is the same in the reverse pass, since the tape replays the same `wp.where`. The gradient is that of the path taken, as for contact pairs and the slack corner of a chord (decision S3).

### 5.5 Where the derivative is one-sided

At a converged state the update is differentiable except where a point sits exactly on a switch. There the derivative taken is that of the branch the forward run chose, and a central difference across the switch will disagree by an amount that shrinks with its step, as measured for the chord corner ([sensitivity.md](sensitivity.md), section 5).

| Switch | When a point is on it | Branch taken |
| --- | --- | --- |
| Start of a transformation | The stress is at a start value | Elastic |
| Saturation | The fraction reaches 0 or 1 inside the step | The saturated value, elastic tangent |
| Load reversal | The strain increment of the step changes sign | That of the new direction |
| Neutral loading | A point on a plateau whose strain did not change in the step. Common: every point of a frame that has come to rest | Nominally elastic, by the tests of the placeholder (`s_trial > s_n`, `s_trial < s_n`); in a run the two stresses agree to round-off and round-off decides (measured at stage 4). The stress and the state are continuous across the switch, so the run does not depend on it. The reverse sweep is still right there, whichever branch was taken, because it replays that one branch for every partial derivative and the dependence on the plateau is carried by `dR/dq` from the steps in which the point moved (checked against differences of runs with a hold, `tests/test_truss_history.py`). What is one-sided is a perturbation that moves this step and not the one before: the forward sweep, which differences each partial derivative on two sides, is wrong there, notices it and refuses |

A smoothed law (rounded corners between elastic and plateau, as the smooth tension-only truss rounds its corner) is the answer where a fit needs derivatives across a switch. It would be a second form beside the sharp one and is a decision (NT5), not part of the first pieces.

### 5.6 Contact, storage, and the cheaper route

**Contact.** Frame against vessel goes through the smooth form of the contact potential, which exists so that the frozen-pair adjoint is exact: pairs enter and leave at zero force and zero stiffness ([contact_in_run.md](contact_in_run.md), piece 6). Nothing changes for history: the contact tangent is in K_n and the pairs of each converged state are stored with it. The contact pattern as an output is one of the smooth measures of `contact/objectives.py`. Not covered: friction between frame and vessel, which is history of its own and is not built in any form; and the crimping tools, if they are driven by sticky contact (refused by the adjoint) and not by `normal displacement` or a contact potential.

**Storage.** The sweep needs the committed history of every converged state: states x points x state size x 8 bytes, beside u, v, a. For an assumed frame of 50,000 integration points, 7 numbers and 220 states that is 0.6 GB; with the 1 GB estimated for the displacements of the open TPVR input it fits one of the GPUs used here. Checkpointing stays reserved (decision S7).

**The cheaper route, when the release is monotonic.** A superelastic law is path-independent along a branch. Suppose that (1) the state of the frame at the end of the crimp, q_c, does not depend on the unknowns; (2) from there to the final state every point unloads without reversing, and in three dimensions without turning its transformation direction; (3) the update is exact over a step of any size along such a path, as the linear kinetic rules are; (4) the final state is at rest. Then the final state is the equilibrium of an elastic frame whose law at each point is the unloading branch from q_c, and the gradient is the static adjoint that exists, `parameter_gradient` at the final state, with the frame's committed history set to q_c in place of that of the step before. Committing at q_c is what matters: with the history of the step before, a frame at rest shows its elastic tangent at every point (neutral loading), and the gradient would be that of a much stiffer frame.

| | Holds | Does not hold |
| --- | --- | --- |
| By parameter | Vessel material and prestretch, loads applied after the crimp: the crimp does not see them | Frame shape, nitinol constants, crimp depth: they change q_c. The history sweep is needed |
| By path | One release into the vessel, run quasi-statically or settled under mass damping | A release that overshoots and comes back (dynamic, lightly damped); a balloon after release; a pressure cycle; repositioning; a strut whose bending reverses during release |
| By output | Outputs of the final state | Outputs of intermediate states |

**A test that says whether it holds, at the cost of one residual evaluation:** evaluate the residual of the final displacements in one step from q_c. If the path was monotonic it is zero to the tolerance of the run; if not, its norm says how far off the surrogate is. The run can also count the points that changed branch after the crimp. Both are to be reported with any gradient taken this way.

So use (a) for one deployment can be served with forward history alone, before the history adjoint exists, and afterwards each checks the other. The history adjoint remains the general mechanism: it is what uses (b) and (c) and a second observation by pressure need.

## 6. The inverse problem of use (a), as an outline

What the design must not close off. This is not a plan for the clinical problem, and nothing here is drawn from patient data.

| Element | What it is | What it asks of the code |
| --- | --- | --- |
| Observations | Positions of frame points after deployment, or diameters at several levels; possibly which part of the frame touches the wall | Outputs that read the final State at chosen nodes; a smooth contact measure. With a target from an image, a distance to a surface and not node-to-node differences (decision H3 of the sensitivity note) |
| Unknowns | A few numbers: a stiffness scale of the vessel wall, perhaps by region; a prestretch | Material parameters by region, and by element when a per-element map exists (decision G4); F0 as it is |
| Known | Frame geometry, nitinol constants at body temperature, crimp diameter, the vessel's shape before deployment | |
| Objective | Sum of squared differences of observed and computed positions, with a prior on what the data do not determine | The Levenberg-Marquardt fit that exists (`sensitivity/fit.py`), which wants the Jacobian: many outputs, few parameters. So the forward sweep needs history as well: dq_n = dQ/du du_n + dQ/dq dq_{n-1} + dQ/dp dp, carried forward beside du |

**What one deployment can identify.** At each level the frame's force against diameter is known and the deployed diameter is observed, so the data give one point of the vessel's force against diameter: a stiffness scale at that distension. They do not separate the constants of a nonlinear wall law from each other (c from k1 and k2 of an HGO wall), stiffness from wall thickness, or stiffness from prestretch. The singular values of the Jacobian will say this for a given model, as they did for the chords ([sensitivity.md](sensitivity.md), section 11), and the fit should take one scale per region with the other constants as priors. A frame on its plateau is the favorable case: its force hardly depends on the diameter, so an error in the measured diameter does not become an error in the force applied.

**What a second observation adds.**

| Second observation | Adds | Asks of the design |
| --- | --- | --- |
| A second device size, or a sizing balloon at known pressure | A second point of the vessel's curve: its nonlinearity | Two runs with shared parameters; the objective sums over runs. Nothing new in the mechanism |
| Diameters at two pressures (systole and diastole) | The tangent stiffness at the working point, with the frame's elastic reloading stiffness in parallel | The frame reloads, so the cheaper route of 5.6 does not hold and the history sweep is needed; outputs at two states of one run |
| Variation along the frame and around it | Regional stiffness | Parameters by region; regularization |

## 7. Verification without FEBio

FEBio has no superelastic material, and no commercial code is available to the project (MJ, December 2, 2026), so no reference solution from one will come. Verification rests on first principles (7.2) and on what is published in the open (7.3). Section 7.1 says what each can and cannot establish, so that the label is used the same way everywhere.

### 7.1 Which label a piece carries

A proposal (decision NT10). The words follow CONTRIBUTING ("where no FEBio counterpart exists, use an analytical or manufactured solution, or explain what the change was checked against") and the register's column "equivalence: none".

| Label, as written in the register row, the note and the pull request | What it takes | What can reach it |
| --- | --- | --- |
| **Verified against FEBio** | The same input run by the pinned FEBio, at a stated tolerance | Stage 1 only: history at integration points, on `viscoelastic` |
| **Verified against exact solutions of the published law; no FEBio equivalent** | All of: (i) every line of the update set beside an equation number of the source paper; (ii) agreement with exact solutions that the model code did not produce: published ones (Aycock, Rebelo and Craven 2024) and closed forms derived here from the published equations and kept in a test-only file, as `tests/febio_closed_forms.py` is for FEBio's materials; (iii) every consistency check of 7.2 passing. Or, in place of (ii), agreement with an independent implementation of the same law on the same input | The constitutive update at a point, in the paths the exact solutions cover: uniaxial stress and uniaxial strain, loading, unloading and partial loops; the bending moment of a section |
| **Unverified: no FEBio equivalent**, followed by "checked for consistency:" and the checks that passed | Anything less | The law on a general three-dimensional path with a turning stress direction; the law in an element under contact (a ring crimped and released, a deployment); every gradient, which in addition names its difference check, as register row A7 does |

Three things do not change a label.

- **Consistency checks** (tangent against differences, dissipation, objectivity, patch test, step refinement, gradients against differences) show that the code does what its own equations say. They are required for every label and sufficient for none above the last.
- **Agreement with a different law** (a code with another superelastic model, matched in its uniaxial plateaus) is a plausibility check, reported as such.
- **Agreement with experiments** is validation of the model for a material, not verification of the code. It is reported under its own name, with the source of the data and of the constants.

### 7.2 From first principles

Each is a test of the stage named, and none needs anything from outside.

| Check | What it holds | Stage |
| --- | --- | --- |
| Closed-form uniaxial response of the chosen law: start and finish strains of both plateaus, plateau slopes, the stress at any strain on each branch | The update at a point against the published equations, once those are transcribed (until then: against the code's own equations, as the placeholder's tests are) | 5 |
| Area of the full loop in closed form (for the placeholder: `eps_L` times the difference of the mean forward and mean reverse plateau stresses); partial loops that start inside a plateau, and inner loops that close | Hysteresis, and the branch from a partly transformed state, which is what use (a) sees | 5 |
| Tension against compression: equal where the law is symmetric; the closed-form ratio of the plateaus where the loading function depends on pressure | The asymmetry parameter | 5, 6 |
| Pure bending of a section, semi-analytic: M(kappa) is the integral of sigma(kappa y) y over the section, with the uniaxial law at each fiber; for a piecewise-linear law it is closed form by layers (elastic core, transforming layer, saturated layer) on a rectangle and a one-dimensional quadrature on a circle. Unloading uses the branch of each fiber | A bent strut of solid elements, under mesh refinement, to its discretization error; a fiber section if one is built. Published moment-curvature relations (7.3) are for comparison of shape | 7 |
| Thermodynamic consistency: the dissipation of every step at every point is non-negative; over a closed strain cycle the work done equals the dissipation, is non-negative, and is zero on an elastic sub-loop; in a run, external work minus the change of stored energy equals the summed dissipation | That the law cannot create energy, on paths where no closed form exists (three-dimensional, non-proportional) | 5, 6, 7 |
| The consistent tangent against central differences of the stress, at the point, on every branch and away from switches; in a run with `check_tangent`, and against the tape | The tangent, which the adjoint needs exact | 4, 6, 7 |
| Objectivity (a rotation applied to F rotates the stress and leaves the internal variables); the solid law in uniaxial stress against the uniaxial law | The finite-strain wrapper; one form against the other | 6 |
| Patch test: a uniform strain history on a distorted mesh gives the uniform stress and the same internal variables at every point, through a full loop | History in the element | 1, 7 |
| Step refinement: the end state of a path taken in 1, 10 and 1000 steps. Equal to round-off where the update is exact along a branch (linear kinetics, proportional path); otherwise convergent at the order of the integration, measured and stated. A step that is cut and repeated gives the result of the uncut run | Integration of the law; rollback | 1, 4, 5, 6 |
| Gradients: central differences of the run at two steps, extrapolated, on steps converged tightly; the forward sweep against the reverse sweep; the cheaper route of 5.6 against the history sweep. Near a switch the differences are read as in 5.5 | Every gradient | 2, 3, 4, 8 |

### 7.3 What is published in the open

Found on December 2, 2026 by searches of OpenAlex, the web and GitHub. "Not read" means the record or abstract was seen and the content was not; nothing is claimed about figures or tables that were not read.

**Exact solutions and benchmarks for the law.**

| Source | What it could serve as | Confirmed, and not |
| --- | --- | --- |
| Aycock, Rebelo and Craven (2024), "Method of exact solutions code verification of a superelastic constitutive model in a commercial finite element solver" (open, also arXiv 2305.19191) | The nearest thing to a reference for the same law: exact solutions for the superelastic model of Abaqus, which is documented as built on Auricchio and Taylor. If the law here is that law with the same options, its exact solutions apply as they are | Record and keywords read (uniaxial strain, monotonic loading, analytical solution). Which paths, constants and tables it gives: not read. Reading it is the first task of stage 5 |
| The numerical examples of Auricchio and Taylor (1997) and Auricchio, Taylor and Lubliner (1997) | Curves from the authors' own implementation, to digitize | Not read; which examples they print is not claimed |
| Auricchio and Sacco (1997, one-dimensional; 1997, beam) | The uniaxial law with two moduli; a superelastic beam | Not read |
| Atanackovic and Achenbach (1989); Rejzner, Lexcellent and Raniecki (2002); Mirzaeifar, DesRoches, Yavari and Gall (2013, open) | Moment-curvature relations of pseudoelastic beams in pure bending, the second with experiments and the third with closed forms | Their laws are their own, so they compare with the semi-analytic check of 7.2 in shape and not digit for digit. Not read |
| Sittner et al. (2009), "Roundrobin SMA modeling" (open) | A benchmark made for model comparison: one superelastic medical-grade NiTi wire in tension, torsion and combined loading at several temperatures, with the results of several models | The paper is open. The datasets are offered for download by the Institute of Physics of the Czech Academy of Sciences (ofm.fzu.cz); the page was found, the files and their terms of use were not opened |

**Test data, for constants and for validation.**

| Source | What it holds | Confirmed, and not |
| --- | --- | --- |
| Reedlunn, Churchill, Nelson, Shaw and Daly (2014, open copy) | Tension, compression and bending of the same superelastic tubes: the asymmetry, and bending as a test of a law fitted in tension | Whether the raw curves are deposited: not confirmed |
| Churchill, Shaw and Iadicola (2009, open) | Isothermal responses of NiTi wire at several temperatures | Curves in figures; no dataset found |
| Pelton, DiCello and Miyazaki (2000) | Properties of medical-grade wire against processing and test temperature: the source for how the plateaus move with temperature | Not read |
| Datasets found by search: Zenodo record 15396379 (tensile tests of NiTi and a Ti-Nb alloy); Mendeley Data rsfg5474tr (axial and torsional loading of superelastic tubes); the NCSU Smart Materials Database (a Dynalloy actuator wire: constant-temperature and minor-loop curves) | Curves as files | None was downloaded; licenses and whether the material is superelastic at body temperature are not confirmed |
| A public database of nitinol curves from a regulator or a standards body | | None found. Paranjape (2023, open) reviews data-driven methods for nitinol implants and asks for open exchange of tools, which suggests there is none |

**Published constants and device simulations.** Each of these papers simulates a nitinol device with a superelastic law of this family and reports its constants; the tables were not read for this note, so no number is quoted. When constants are taken they are quoted with the paper, the table and the temperature.

| Source | Subject |
| --- | --- |
| Petrini, Migliavacca, Massarotti, Schievano, Dubini and Auricchio (2005) | Shape-memory behavior in biomedical devices, with the model of this family |
| Kleinstreuer, Li, Basciano, Seelecke and Farber (2008) | Nitinol stent grafts: crimp, deployment, fatigue |
| Auricchio, Conti, Morganti and Reali (2010) | From the constitutive model to stent deployment |
| Azaouzi, Makradi and Belouettar (2012) | Deployment of a self-expanding stent in an artery |
| Dordoni et al. (2014, open) | Fatigue of peripheral nitinol stents |

Their crimp, release and radial-force results are curves in figures for devices whose geometry is mostly not published, so they can show that a generated ring behaves like a published one (two plateaus, their ratio) and cannot serve as a reference to a tolerance. No open stent benchmark with its geometry, constants and radial force as data was found.

**Open-source codes that could be run as an independent reference.**

| Code | License | What was found | Use |
| --- | --- | --- | --- |
| simcoon (`3MAH/simcoon`) | GPL-3.0 (from the repository) | A C++ library with Python bindings and a material-point driver; its sources hold unified SMA transformation laws (`unified_T`, `unified_TR`) and a superelastic example. Active in December 2026 | The one open code confirmed to have a superelastic law. It is a different model (a unified transformation law, not Auricchio and Taylor's), so by 7.1 a comparison is a plausibility check on uniaxial loops with matched plateaus. Run beside this code, never copied into it: the license does not allow that in an Apache-2.0 package. Not installed or run for this note |
| The Abaqus user materials of the Texas A&M SMART and MAESTRO groups (the model of Lagoudas et al. 2012) | Not confirmed | Listed for download by the group; they need Abaqus | None here |
| `maestrolab/SMA_REACT` | BSD-3-Clause | A calibration tool for that model | Possibly for fitting constants to a curve; not examined |
| CalculiX | GPL | Its forum states there is no superelastic material and that a user material would be needed; the source was not searched | None unless a user material is written, which would not be independent |
| MOOSE, MFront/TFEL, Code_Aster, FEniCS-based codes | | Searched (GitHub code search of MOOSE and TFEL; the web for all four): no superelastic or shape-memory law found | **Could not confirm that any has one.** Absence in a search is not proof |
| OpenRadioss | AGPL-3.0, by the forks seen | Altair documents a superelastic law after Auricchio (LAW71) for Radioss | **Could not confirm** that the open source tree holds it: the main repository was not reachable from here. If it does, it would be the one independent implementation of the same family, in an explicit code; worth one more look |
| Sierra/SM (Sandia) | Not open | Its manual documents an SMA model after Lagoudas | None |

Readings.

- **The same-law reference is on paper, not in a code**: the exact solutions of Aycock, Rebelo and Craven, and the source papers' own examples. Stage 5 starts by reading them.
- **No open code was confirmed to hold the same law.** simcoon is a real, runnable second opinion on uniaxial loops and nothing more.
- **For constants and validation** the Roundrobin wire data are the first to try, because they were made for this purpose and include loading other than tension.

### 7.4 What this leaves unverified

By 7.1, with what was found: the law at a point can reach "verified against exact solutions of the published law". The law on non-proportional three-dimensional paths, the frame in contact with a vessel, and every gradient stay "unverified: no FEBio equivalent" with their consistency checks named, unless an independent implementation of the same law turns up. For use (a) the gradient is the product, and its evidence is the three-way agreement of stage 8: central differences, the history sweep and the cheaper route.

## 8. Staged plan

Each stage is a pull request of its own with its tests, and none starts before the one above it is merged. Stages 1 to 3 contain no nitinol and are useful without it.

**Status, December 2, 2026.** Stage 1 is on `main` (pull request 98; [materials.md](materials.md), "History at the integration points"): `ma05` and `ma06` of the suite and five generated inputs against FEBio, one of them with cut time steps. `bp18` is not among the suite problems compared yet. Stage 2 is on `main` (pull request 99; [sensitivity.md](sensitivity.md), section 7, "Through material history"): gradients against differences of whole runs, static, dynamic and through cut time steps. Two reverse passes over one recorded tape give gradients that agree with differences (NT9); what they cost against one pass has not been measured. Stage 3 is on `main` (pull request 101; same section): the columns of the forward sweep against the reverse sweep and against differences of runs. Stage 4 is on `main` since December 3 (pull request 127): the placeholder as the truss material `superelastic truss`, a wire through a whole loop against the law's own integration, both sweeps on a three-bar truss against differences of runs, and the switches of 5.5 at the point. It found that the forward sweep of stage 3 is wrong where a point waits on a plateau (5.5, neutral loading); it now checks each difference for a kink and refuses. Lifting that needs the partial derivatives of the update by one branch, as the tape gives them, in the forward direction. Stage 5 is built and not merged. MJ supplied three papers, all read in full: Auricchio and Taylor (1997, finite strain), Auricchio, Taylor and Lubliner (1997) and Auricchio and Sacco (1997). What they settled:

- **The first uniaxial law** in `nitinol.py` is the linear flow rule of the first two papers in uniaxial stress with alpha at zero. Its closed-form update satisfies their time-discrete equations to round-off for any step size, and which transformation it takes to be active is decided as in their algorithm (the trial stress against the start stress and against the stress of the last step; the complete transformation where the solution would pass it).
- **A second uniaxial law**, `NITINOL_SUPERELASTIC_TWO_MODULI`, as NT6 chose: the two moduli of Auricchio and Sacco with their Reuss rule, and the tension-compression asymmetry of Auricchio, Taylor and Lubliner (their alpha). Along a branch the fraction is linear in the stress whatever the modulus, so the update is still a closed form (one quadratic), exact for any step size, with an exact tangent. On trusses it is asked for by `E_martensite` or `alpha` in a `superelastic truss` material.
- **One difference from the papers, kept on purpose:** a step that enters a plateau counts the transformation from the start stress, which integrates the rate equation exactly. The papers' discrete equations count from the stress of the last step, so for such a step their result depends on the step size.
- **Two moduli with alpha is in neither paper.** Each part is from its paper; the combination is this code's.
- **Evidence** (`tests/test_superelastic_against_paper.py`, 17 tests, on the constants the papers give for an NDC wire): the papers' discrete equations as residuals; the complete transformations; one step against two hundred; the second law against the first for equal moduli; its tangent against differences; tape gradients through a path with respect to its eight parameters; the ratio of the start stresses in compression and tension, and alpha back from them by the papers' formula.
- **For stage 6** the papers give the three-dimensional loading functions with the pressure term, the reorientation of martensite, the return map and the consistent tangent, at small strain (Auricchio, Taylor and Lubliner, section 5) and at finite strain in logarithmic stretches (Auricchio and Taylor, section 4).
- **Still open in stage 5:** no comparison with a measured curve (the papers show their fits as figures only), and Aycock, Rebelo and Craven (2024) has not been worked through for its exact solutions.

Stages 6 to 9 are not started.

| # | Piece | Done looks like |
| --- | --- | --- |
| 1 | History at hex8 integration points: committed and trial arrays, commit, rollback on a cut step, the State's reference, the restart record. First law: FEBio's `viscoelastic` around a solid model | Those of the suite inputs `ma05`, `ma06` and `bp18` that the coverage report then finds runnable, with FEBio's steps and iterations; a generated hex8 block, stress and displacement against a FEBio run at the tolerances of the other materials; a run with a cut step gives the result of the run without one; a restart continues to the same end state. CPU and GPU |
| 2 | The history adjoint in `run_gradient` (5.1, 5.2), with history through a static step | On a viscoelastic block of a few elements, three or more steps: every parameter (moduli, relaxation times, a load) against central differences of the run to 1e-6, static and dynamic. A smooth law, so no switch is involved. With the q lines left out the test fails |
| 3 | History in the forward sweep | Its columns against the adjoint of stage 2 contracted with a random weight, as in `tests/test_forward_sensitivity.py` |
| 4 | The uniaxial placeholder on the truss domain (remove `require_no_history` for trusses) | A truss cycled through a loop in a run reproduces `integrate`; gradients of a displacement with respect to all six constants and a load against differences away from switches; the one-sided cases of 5.5 each shown by a test that names the branch taken |
| 5 | The equations of the model transcribed from the papers and checked: uniaxial first. The placeholder's warning comes off or the law is corrected | Aycock, Rebelo and Craven (2024) and the source papers read first. A reader can put each line of the update beside an equation number; the uniaxial checks of 7.2 from a test-only file of closed forms; the published exact solutions that apply. A row in [beyond_febio.md](beyond_febio.md) and [deviations.md](deviations.md) with the label 7.1 gives it |
| 6 | The three-dimensional law at a material point: update, consistent tangent, custom adjoint if a local iteration is needed | Tangent against differences of the stress to 1e-9; uniaxial stress against stage 5; objectivity; dissipation and the closed-cycle balance on non-proportional paths; step refinement; tape gradients with respect to F, the constants and the committed state against differences; the same on a GPU. Label by 7.1: the uniaxial paths as stage 5, general paths "unverified" |
| 7 | The law in hex8, then tet4 | `check_tangent` on a bent strut; a generated ring crimped by `normal displacement` and released, with its radial force against diameter showing two plateaus; the patch test through a loop; the bent strut against the semi-analytic moment of 7.2 under refinement; the energy balance of the run. Label: "unverified: no FEBio equivalent", checks named |
| 8 | Use (a) on a generated public example: a ring released into a prestretched tube, smooth contact. The cheaper route of 5.6 with its test, and the history sweep | Gradient of the deployed diameters with respect to the tube's parameters and prestretch: both routes against each other and against differences. The tube's stiffness scale recovered from the model's own deployed shape by `levenberg_marquardt`. The singular values reported |
| 9 | Shape: `X` of a solid domain as a parameter (5.3). Independent of stages 1 to 8 | dR/dX against differences; the gradient of an output with respect to a morph of a generated strut through a solve |

### 8.1 The order after stage 5, for beams (December 2, 2026)

MJ: superelastic beams are what is most likely to be used (NT1). The devices in view are self-expanding valves (TPVR) and septal occluders (Amplatzer and the like): wire frames and braided wire meshes, for which beams make the most sense. That sets what the beam has to have in the end, beyond the pieces below: a round wire section first and a rectangular strut second; large rotations (a braided disc is folded into a catheter); contact of beams with tissue; and for a braid, what holds crossing wires together, which is not designed. Stages 1 to 5 stand as built: the history mechanism, both sweeps and the uniaxial law are what a beam with a fiber section needs. Stages 6 and 7 (the three-dimensional law, and that law in hex8 and tet4) move behind the beam; stage 9 (shape of a solid) stays independent. The beam stages, each a piece of its own:

| # | Piece | Done looks like |
| --- | --- | --- |
| B1 | A fiber-integrated section in FEBio's beam, forward only: the axial force and the two bending moments from a uniaxial law integrated over the fibers of the cross section, with committed and trial history per fiber; shear and torsion stay elastic, as in every fiber beam of this kind | With the linear law it **reduces** to FEBio's `linear-beam` on the beam inputs that are held against FEBio, to the accuracy of the section rule; a cantilever of the superelastic law in pure bending against the moment-curvature relation integrated from the same law by quadrature (and against Atanackovic and Achenbach 1989 where it applies); a cut time step and a restart leave the fiber history right. Label: "unverified: no FEBio equivalent" beyond the linear law |
| B2 | A form of the beam with gradients (BM2 of [beams.md](beams.md)): FEBio's element keeps the rotation of each integration point as a product of the increments of the Newton iterates, so a converged state is not a function of the nodal values and neither sweep can differentiate it. A second form, beside FEBio's, whose point rotation and curvature are functions of the nodal unknowns of the step and of the state committed at the step before | The second form against FEBio's element on the beam inputs, with the difference measured and stated (it is another interpolation, so equal only in the limit of small increments); `check_tangent`; the adjoint of a static state against differences |
| B3 | B1 on B2, in both sweeps: the fiber history and the committed rotations are the history q of section 5 | A superelastic cantilever and a ring of beams, loaded and released: every constant of the law, the section dimensions and a load against differences of runs; the one-sided cases of 5.5 |
| B4 | Use (a) with a wire frame: a ring of beams released into a prestretched tube | As stage 8, with beams. Needs contact between beams and a surface, built since as the edge contact of [beams.md](beams.md), section 12; a first ring in a vessel is its section 13.1 |

**B1 is built (December 2, 2026; on `main` since December 3, pull request 127):** `elements/fiber_beam_domain.py`, the material `superelastic beam`, `tests/test_fiber_beam.py` (13 tests, CPU and GPU).

- **Reduces to FEBio's beam.** With start stresses that are never reached, a run is that of `linear-beam` to round-off on the two beam inputs held against FEBio (the static cantilever in three dimensions with unequal `I1` and `I2`; the dynamic spun arm), for round and rectangular rules of any size: the fibers carry the `A`, `I1`, `I2` of the input exactly.
- **Pure bending.** A cantilever of three-node elements turned at its tip to an outer fiber strain of 4 % and back: the moment at every state is the law integrated over the same fibers along the curvature history (1e-8), there is no axial force, the loop closes with hysteresis, and the 64 fibers of the default round rule are within 2 % of 2304.
- **The tangent** of an element whose section is partly transformed under tension and bending, against differences of the residual: the coupling of the axial force to the curvatures, which FEBio's linear material never has, is in it.
- **Found: FEBio's two-node element needs a fine mesh with a superelastic section.** In bending it has a shear strain at its Gauss points of the order of the angle the element turns through (the rotation varies along it and the tangent does not). FEBio's beam has it too, and with a linear section the moment does not feel it. It leaves an axial strain of second order, and a superelastic section does feel that: with 4 two-node elements turning 0.4 rad each the moment at the largest curvature is off by more than a tenth; with 16 by a sixteenth of that. Three-node elements bend without it. For a wire frame this is a meshing rule to state, or a reason for a reduced rule in the form of B2.
- **Found: Newton's iteration at the switches.** With a superelastic section the iteration takes 6 or 7 iterations a time step where FEBio's linear beam takes 3 or 4, and with time steps twice as large it did not converge in one step of the unloading, where many fibers leave the lower plateau at once. FEBio's time stepper would cut the step. A smoothed law (NT5) is the other answer.
- **Not in B1:** gradients (B2, B3); a time step cut by the run with fibers (not tested on its own: the commit and restart are); outputs of the fibers in the plot file (the fraction is read from the domain).

**B2 is built (December 2, 2026; on `main` since December 3, pull request 127):** `elements/invariant_beam_domain.py`, the domain type `invariant-beam`, with FEBio's linear section; the design, its choices and what was measured are in [beams.md](beams.md), section 12. In short: the strains come from the relative rotation of the two nodes, with one section at the middle, and the nodal rotation vector is added to, so the state alone gives the element and `parameter_gradient` works on it as it is. It reproduces a half circle exactly at the nodes, agrees with FEBio's three-node beam on a fine mesh, and its gradients agree with differences of runs. Found on the way: FEBio's two-node beam is far too stiff on a coarse mesh of a slender beam (a tip that moves a ninth of what it should on 4 elements), which matters for any wire frame run with it. 

**Since then, on the same day:** the rotation rows of the beam are conjugate to its rotation vectors, so its tangent is symmetric (BM4); it runs dynamic steps, with gradients through them; and its tangent no longer differentiates the fibers, which made a linearization with 64 fibers a section 12 times faster on a GPU ([beams.md](beams.md), section 12). It has contact with a surface in two forms, both with gradients through them: the smooth form of the edge-to-surface contact potential, and a frictionless penalty contact that is the counterpart of sliding-elastic for an edge. MJ, the same day: crossings in a braid are not to be worried about, and a whole turn of a node is probably not needed. **B4 is built in its smallest form** (`tests/test_ring_in_tube.py`; [beams.md](beams.md), section 13): a superelastic zigzag ring crimped and released into a vessel, with the gradient of its deployed radius with respect to the vessel's stiffness, the constants of the law and the wire's radius against differences of runs. Section 13 of the beam note has what contact a thin and possibly covered wire needs, a first design of friction, and the steps from here to a beam-based TPVR expansion.

**B3 is built (December 2, 2026; on `main` since December 3, pull request 127):** the fiber section with the superelastic laws and its history on the invariant beam, in the reverse sweep ([beams.md](beams.md), section 12, "With a superelastic section"). Pure bending is exact on 4 elements; gradients of a bent and partly released cantilever agree with differences of runs for every constant of the law, the section and the loads. The forward sweep refuses a superelastic section (5.5): the reverse sweep is the one for these devices. From the beam paper of Auricchio and Sacco (1997), read through a reader's report: its section is this one (plane sections, the same law, the same Reuss modulus) on a small-deflection beam without shear; its rectangular section in pure bending is reproduced (the plateau moment to 1 %, the peak and the unloading plateau read from its figure to 2 and 3 %; `tests/test_superelastic_against_paper.py`). Two things it shows that matter here: matching its three-point bending experiment needs constants in compression that are not those of tension (stresses doubled, a transformation strain of 7 % against 10 %), which one alpha cannot give, so the law now has them: two ratios, of the transformation stresses and of the transformation strain in compression to those in tension, of which alpha is one case (`compression_stress_ratio`, `compression_strain_ratio` in an input); and with them the neutral axis moves by strains of percents and fibers transform back while the section is still being loaded, so every fiber needs the full law, as it has here.

What this needs that is not decided: the section shapes (round wire first; a rectangular strut of a laser-cut frame second) and the rule over the section; whether torsion and shear may stay elastic for the devices in view (a braided or bent wire frame works mostly in bending, which is the assumption); and BM2, which has been "none for now" and is a question for Jeff.

Not in the plan: friction; a smoothed law (NT5); temperature dependence; fatigue criteria beyond writing the strains out; the open TPVR inputs with a superelastic frame, which follow stage 8 as an example once constants for a real alloy are in hand.

## 9. Decision points

The third column is what the first version does. Each was a proposal until December 2, 2026, and was taken on MJ's word to proceed with documented choices; none was discussed with the reviewer named, so each stays open to review, and a different answer changes the stage named in section 8 and not the mechanism of section 5.

| ID | Question | Taken for the first version | To review |
| --- | --- | --- | --- |
| NT1 | Is the first target for use (a) a solid frame (as the open inputs are) or a wire frame as beams? | **Beams.** MJ, December 2, 2026: "superelastic beams are what we are most likely to use". The first version had taken solid; the order of the stages changes (section 8.1) and the mechanism of section 5 does not | MJ |
| NT2 | Is the cheaper route of 5.6 wanted as a result in its own right, or only as a check of the history sweep? | Both: it is nearly free once stage 7 exists, and the test of 5.6 says when it may be used | MJ |
| NT3 | Which history law proves the foundation: FEBio's `viscoelastic`, or damage | `viscoelastic`: smooth, in the suite, and wanted by the fiber inputs anyway | MJ, Steve |
| NT4 | A fiber-integrated section and a form with gradients for the beam | **Now**, since NT1 is beams: two additions past FEBio (with BM2 of the beam note), in the order of section 8.1 | MJ, Jeff |
| NT5 | A smoothed form of the law for fits that cross a switch | Not until a fit shows the need, as the smooth chord law followed a measurement | MJ |
| NT6 | Linear or exponential kinetic rules; one modulus or two; symmetric or not | Linear, two moduli, asymmetry as a parameter that defaults to none: closed-form updates, and what section 2 says use (a) is sensitive to | MJ |
| NT7 | Would FEBio want a superelastic material, and under what name and parameter names? If so the input names here follow it, and FEBio becomes the reference | Ask once stage 5 has equations to show; until then names follow the papers | Jeff, Steve |
| NT8 | Where history lives: in the domain with a reference from the State (section 4) | As proposed; it also answers BM1 for materials | Warp team, Steve |
| NT9 | Two reverse passes over one recorded tape per step (5.2): is replaying a tape with different seeds the intended use, and is it as cheap as one pass each? | As proposed, measured at stage 2. The same question as G3 of the sensitivity note | Warp team |
| NT10 | The labels of section 7.1: may a piece with no FEBio equivalent be called "verified against exact solutions of the published law", and on what evidence? | As in 7.1: three labels, and consistency checks alone never lift "unverified" | MJ, Steve |

### 9.1 How the first version can be made more advanced

The first version is the smallest law and plumbing that give use (a) a gradient on a public example. What it leaves out, in the order the applications are likely to ask for it, with what each needs. None is planned until something measured asks for it.


**Fidelity, as a question to come back to** (MJ, December 2, 2026): depending on how fast the fiber-section beam is on a GPU for a whole device, two levels may be wanted, a low-fidelity one for searches and a high-fidelity one for results. The effective-modulus form of `nitinol.py` (level 1, a step in E) may already be the low one; a section of few fibers, or a moment-curvature law fitted to the fiber section, are others. Not to be explored until the cost of the fiber section on a device mesh has been measured. Level 1 on a beam is built since December 6, 2026 (`effective_modulus_nitinol_beam`; [beams.md](beams.md), section 12): a release factor on E and G with a gradient on the `invariant-beam`.

| Beyond the first version | When it would be wanted | What it needs |
| --- | --- | --- |
| Tension-compression asymmetry switched on; two moduli | A device result: struts bend, and the two plateaus differ in real alloys | A value for the parameter of the loading function, from a compression or bending test (Reedlunn et al. 2014 show the size of the effect). The parameter exists from the start (NT6) |
| Exponential kinetic rules | A measured loop whose plateaus are visibly curved | A local iteration, so the custom adjoint of 5.4; the step-refinement check then shows a convergence order, not exactness, and the cheaper route of 5.6 holds only to that order |
| Plateaus that follow temperature | Crimp at one temperature and release at another (a chilled catheter) | Temperature as a field the law reads, on a load curve; the constants' slope with temperature (Pelton et al. 2000). No heat equation |
| Permanent set and cyclic drift of the loop | Over-crimp, repeated loading, fatigue life | A plastic internal variable beside the fraction: a longer state vector and a second active set. The history mechanism is unchanged |
| A law with a tensor internal variable (Souza et al. 1998; Auricchio and Petrini 2004) | Strongly non-proportional loading, where the transformation direction must reorient | A constrained local problem with its custom adjoint. The contract of section 4 already carries a state of any length |
| A multiplicative finite-strain form in place of the law on the logarithmic strain | Transformation strains large enough for the two to differ visibly; to be measured on a strut at 8 to 10 percent | A different wrapper around the same update |
| tet4 frames | The open device inputs as they are | Point data in `fem_domain`, or a dedicated tet4 kernel (stage 7) |
| A beam with a fiber section and gradients | A wire or braided device (NT4) | Two additions past FEBio; decision BM2 of the beam note |
| A smoothed law | A fit that stalls at a switch (NT5) | A second form beside the sharp one, reducing to it at zero smoothing, as the smooth chord laws do |
| Friction between frame and vessel | Migration, foreshortening, anchoring | Contact with history; not built in any form |
| Checkpointing of the stored histories | A model whose states no longer fit a GPU | Recompute between checkpoints (decision S7) |
| Parameters by element; a prior; second derivatives | Regional vessel properties and their uncertainty in use (a) | A per-element material map (decision G4); regularization in the fit; Gauss-Newton curvature from the Jacobian that exists |
| An independent same-law reference | To lift the label of the frame in contact (7.4) | An open code confirmed to hold the law, or a FEBio material (NT7) |

## 10. What is needed from the user

1. **Nitinol constants and a test curve**: a uniaxial loop (loading and unloading) of the material of a device, at body temperature, with the alloy's plateau stresses, transformation strain and moduli. Public or publishable, since this repository is open; anything lab-private goes to the private repository with its fit. Without one, the open wire data of section 7.3 are used, and the constants are then not those of a device.
2. **A word on the labels of section 7.1** (NT10), since they set what the project will call verified where neither FEBio nor a commercial code can be the reference.
3. **The target device**: solid (laser-cut) or wire, which decides NT1 and NT4; and whether its crimp is one monotonic step followed by one release, which decides how far the cheaper route goes.
4. **One example of what a deployment gives as observations**: which points or diameters of the frame are seen, in what image, with what accuracy, and whether two pressures or two sizes are ever available. A description is enough; no patient data.
5. **A word on any choice of section 9** that should be different. The first stages go ahead on them as recorded.

## 11. References

Checked through OpenAlex on December 2, 2026.

- Auricchio F, Taylor RL, Lubliner J. Shape-memory alloys: macromodelling and numerical simulations of the superelastic behavior. Comput Methods Appl Mech Engrg 146 (1997) 281-312. [doi:10.1016/s0045-7825(96)01232-7](https://doi.org/10.1016/s0045-7825(96)01232-7)
- Auricchio F, Taylor RL. Shape-memory alloys: modelling and numerical simulations of the finite-strain superelastic behavior. Comput Methods Appl Mech Engrg 143 (1997) 175-194. [doi:10.1016/s0045-7825(96)01147-4](https://doi.org/10.1016/s0045-7825(96)01147-4)
- Auricchio F, Sacco E. A one-dimensional model for superelastic shape-memory alloys with different elastic properties between austenite and martensite. Int J Non-Linear Mech 32 (1997) 1101-1114. [doi:10.1016/s0020-7462(96)00130-8](https://doi.org/10.1016/s0020-7462(96)00130-8)
- Auricchio F, Sacco E. A superelastic shape-memory-alloy beam model. J Intell Mater Syst Struct 8 (1997). [doi:10.1177/1045389x9700800602](https://doi.org/10.1177/1045389x9700800602)
- Souza AC, Mamiya EN, Zouain N. Three-dimensional model for solids undergoing stress-induced phase transformations. Eur J Mech A/Solids 17 (1998) 789-806. [doi:10.1016/s0997-7538(98)80005-3](https://doi.org/10.1016/s0997-7538(98)80005-3)
- Auricchio F, Petrini L. A three-dimensional model describing stress-temperature induced solid phase transformations: solution algorithm and boundary value problems. Int J Numer Methods Engrg 61 (2004) 807-836. [doi:10.1002/nme.1086](https://doi.org/10.1002/nme.1086)
- Michaleris P, Tortorelli DA, Vidal CA. Tangent operators and design sensitivity formulations for transient non-linear coupled problems with applications to elastoplasticity. Int J Numer Methods Engrg 37 (1994) 2471-2499. [doi:10.1002/nme.1620371408](https://doi.org/10.1002/nme.1620371408)
- Simo JC, Taylor RL. Consistent tangent operators for rate-independent elastoplasticity. Comput Methods Appl Mech Engrg 48 (1985) 101-118. [doi:10.1016/s0045-7825(85)90054-4](https://doi.org/10.1016/s0045-7825(85)90054-4)
- Aycock K, Rebelo N, Craven B. Method of exact solutions code verification of a superelastic constitutive model in a commercial finite element solver. Adv Eng Softw 191 (2024) 103609. [doi:10.1016/j.advengsoft.2024.103609](https://doi.org/10.1016/j.advengsoft.2024.103609); [arXiv:2305.19191](https://arxiv.org/abs/2305.19191)
- Atanackovic TM, Achenbach M. Moment-curvature relations for a pseudoelastic beam. Continuum Mech Thermodyn (1989). [doi:10.1007/bf01125887](https://doi.org/10.1007/bf01125887)
- Rejzner J, Lexcellent C, Raniecki B. Pseudoelastic behaviour of shape memory alloy beams under pure bending: experiments and modelling. Int J Mech Sci (2002). [doi:10.1016/s0020-7403(02)00011-5](https://doi.org/10.1016/s0020-7403(02)00011-5)
- Mirzaeifar R, DesRoches R, Yavari A, Gall K. On superelastic bending of shape memory alloy beams. Int J Solids Struct (2013). [doi:10.1016/j.ijsolstr.2013.01.035](https://doi.org/10.1016/j.ijsolstr.2013.01.035)
- Sittner P, Heller L, Pilch J, Sedlak P, Frost M, et al. Roundrobin SMA modeling. ESOMAT 2009. [doi:10.1051/esomat/200908001](https://doi.org/10.1051/esomat/200908001)
- Reedlunn B, Churchill CB, Nelson EE, Shaw JA, Daly SH. Tension, compression, and bending of superelastic shape memory alloy tubes. J Mech Phys Solids (2014; OpenAlex gives 2013). [doi:10.1016/j.jmps.2012.12.012](https://doi.org/10.1016/j.jmps.2012.12.012)
- Churchill CB, Shaw JA, Iadicola MA. Tips and tricks for characterizing shape memory alloy wire: part 2, fundamental isothermal responses. Exp Tech (2009). [doi:10.1111/j.1747-1567.2008.00460.x](https://doi.org/10.1111/j.1747-1567.2008.00460.x)
- Pelton AR, DiCello J, Miyazaki S. Optimisation of processing and properties of medical grade Nitinol wire. Minimally Invasive Therapy and Allied Technologies (2000). [doi:10.3109/13645700009063057](https://doi.org/10.3109/13645700009063057)
- Paranjape HM. Advancing nitinol implant design and simulation through data-driven methodologies. Shape Mem Superelasticity 9 (2023) 127-143. [doi:10.1007/s40830-023-00421-5](https://doi.org/10.1007/s40830-023-00421-5)
- Petrini L, Migliavacca F, Massarotti P, Schievano S, Dubini G, Auricchio F. Computational studies of shape memory alloy behavior in biomedical applications. J Biomech Eng (2005). [doi:10.1115/1.1934203](https://doi.org/10.1115/1.1934203)
- Kleinstreuer C, Li Z, Basciano CA, Seelecke S, Farber MA. Computational mechanics of Nitinol stent grafts. J Biomech (2008). [doi:10.1016/j.jbiomech.2008.05.032](https://doi.org/10.1016/j.jbiomech.2008.05.032)
- Auricchio F, Conti M, Morganti S, Reali A. Shape memory alloy: from constitutive modeling to finite element analysis of stent deployment. Comput Model Eng Sci (2010). [doi:10.3970/cmes.2010.057.225](https://doi.org/10.3970/cmes.2010.057.225)
- Azaouzi M, Makradi A, Belouettar S. Deployment of a self-expanding stent inside an artery: a finite element analysis. Mater Des (2012). [doi:10.1016/j.matdes.2012.05.019](https://doi.org/10.1016/j.matdes.2012.05.019)
- Dordoni E, Meoli A, Wu W, Dubini G, Migliavacca F, et al. Fatigue behaviour of Nitinol peripheral stents: the role of plaque shape studied with computational structural analyses. Med Eng Phys (2014). [doi:10.1016/j.medengphy.2014.03.006](https://doi.org/10.1016/j.medengphy.2014.03.006)
- Lagoudas D, Hartl D, Chemisky Y, Machado L, Popov P. Constitutive model for the numerical analysis of phase transformation in polycrystalline shape memory alloys. Int J Plast (2012; OpenAlex gives 2011). [doi:10.1016/j.ijplas.2011.10.009](https://doi.org/10.1016/j.ijplas.2011.10.009)
- Zelonis CN, Maheshwari J, Wu W, Maas SA, Aslan S, Sunderland K, et al., Weiss JA, Jolley MA. Integrated open-source framework for simulation of transcatheter pulmonary valves in native right ventricular outflow tracts. Preprint (2025). [arXiv:2507.06337](https://arxiv.org/abs/2507.06337)

Not scholarly works, so not checked there: ASTM F2516 (tension testing of nickel-titanium superelastic materials), whose designation is from memory; the code repositories, dataset records and manuals of section 7.3, which are named as found by search on the same day.
