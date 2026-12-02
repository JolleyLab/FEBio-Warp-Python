# Superelastic nitinol: a material with history, built around the gradients

Design note, December 2, 2026 (v0.1). Design only: no constitutive code comes with it, and nothing here is settled. It continues "Nitinol at two levels" of [materials.md](materials.md) and "A gradient through material history: not explored" of [sensitivity.md](sensitivity.md), section 5.

**Scope.** What a superelastic law for device frames has to give the applications, which law, what the code lacks for it (history at solid integration points), how a run with history is differentiated, and the order of small pieces to build. The centre is section 5: one adjoint for a path-dependent run that treats every parameter alike.

**What this rests on.** The code on `main` at `40ccdd9`: `materials/models/nitinol.py`, `materials/uniaxial.py`, `sensitivity/`, `assembly/system.py`, `elements/brick_domain.py`, `elements/beam_domain.py`. FEBio 4.13.0 at `e4df3f8`: no source file mentions superelastic, shape memory or nitinol (searched again for this note). The papers of section 11, each checked through OpenAlex; their equations have not yet been transcribed, as `nitinol.py` already says of its own.

## 1. Summary

- **The use that matters most** is a deployment that samples the vessel: the deployed shape of a frame, seen in an image, carries information about vessel properties that are not known. The gradient wanted is of deployment outputs with respect to the vessel's material parameters and prestretch, through a run in which the frame is superelastic and in contact with the vessel. The nitinol constants are known inputs there.
- **That gradient still needs the history of the frame in the adjoint.** A change of a vessel parameter changes the displacements of every step of the release, and through them the internal variables of the frame. So there is no shortcut by parameter kind; there is one by path (next but one point).
- **One mechanism serves all three uses.** The reverse sweep over steps gains an adjoint of the internal variables, carried from step n+1 to n. It costs one more reverse pass of the tape per step and no further solve. Vessel parameters, prestretch, loads and nitinol constants then come out of the same sweep at once. Frame shape needs one thing more that is not about history: reference coordinates of solids as a parameter array.
- **A cheaper route exists when the release is monotonic**: the static adjoint at the final state, with the history of the frame committed at the end of the crimp. It needs forward history only, and a test of the forward run says whether it holds (section 5.6). It serves use (a) for a single deployment and not shape, nitinol constants or a pressure cycle.
- **The foundation is missing, not the law.** No element runs a material with history today. The first pieces are history at hex8 integration points and its adjoint, proven on FEBio's `viscoelastic`, which FEBio can verify, before any superelastic law is written.
- **No FEBio equivalent.** Every superelastic piece is "unverified: no FEBio equivalent" until one of the references of section 7 is in hand, and gets a row in [beyond_febio.md](beyond_febio.md) with its code.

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

The model proposed is that of Auricchio, Taylor and Lubliner (1997) and Auricchio and Taylor (1997): one scalar internal variable, the martensite fraction, driven by stress between start and finish values, with linear or exponential kinetic rules, a pressure-dependent loading function for asymmetry, and transformation strain along the stress deviator. To our knowledge it is the basis of the built-in superelastic materials of the commercial codes device makers use; that is from memory of their manuals and is to be confirmed before the note relies on it (it decides how useful a commercial-code reference is, section 7).

| Form | Source | State per point | Cost | Elements here that could carry it |
| --- | --- | --- | --- | --- |
| Uniaxial, small strain on the logarithmic stretch | Auricchio and Sacco (1997, one-dimensional); the placeholder in `nitinol.py` is of this kind | 2 numbers (fraction, stress at the last branch change) | Closed-form update for linear kinetics, as the placeholder has: no local iteration | Trusses (`linear-truss` domain; the truss law is already Kirchhoff stress on ln(lambda)). Refused today by `require_no_history` |
| Uniaxial, at the fibers of a beam section | Auricchio and Sacco (1997, beam) | 2 per fiber; tens of fibers per section point | Cheap per fiber. But FEBio's `linear-beam` has no section integration (its material is linear in the resultants), so a fiber section is an addition past FEBio, and the beam has no gradients yet ([beams.md](beams.md), section 6, decision BM2) | `linear-beam`, after two additions |
| Three-dimensional, small-strain law evaluated on the logarithmic strain of F | Auricchio and Taylor (1997); Auricchio, Taylor and Lubliner (1997) | The fraction and, if the transformation direction is stored, a symmetric tensor: 1 to 7 numbers | A return map per point. Expected to reduce to one scalar equation for linear kinetics; to be confirmed when the equations are transcribed. A 6x6 consistent tangent | hex8 (`brick_domain`, which has per-point arrays since the prestrain constraints). tet4 runs through `warp.fem` (`fem_domain`, "no per-point history") and needs point data there or a dedicated kernel |
| Three-dimensional with a tensor internal variable | Souza, Mamiya and Zouain (1998); Auricchio and Petrini (2004) | 6 numbers | A constrained local problem (a norm bound on the transformation strain) | Not proposed: named because a reference solution may come from a code that uses it |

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
| Neutral loading | A point on a plateau whose strain did not change in the step. Common: every point of a frame that has come to rest | Elastic, by the tests of the placeholder (`s_trial > s_n`, `s_trial < s_n`). The sweep is still right there, because the dependence on the plateau is carried by `dR/dq` from the steps in which the point moved; what is one-sided is a perturbation that moves this step and not the one before |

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

FEBio has no superelastic material, so by the project's rule each superelastic piece is stated as "unverified: no FEBio equivalent" until one of these is in hand, and each reference used is named with the result.

| Reference | Holds | State |
| --- | --- | --- |
| Closed forms of the uniaxial law: start and finish strains of both plateaus, the area of the loop, inner loops, independence of the step size | The update at a point | In the tests for the placeholder; they check the code against its own equations, not the equations against the papers |
| The equations of the source papers, transcribed line by line, and their printed numerical examples | That the law is the published one | Not done. Which examples the papers print is to be read; none is claimed here |
| A uniaxial test curve of the wire or tube the device is made of (the tension test of ASTM F2516), at body temperature | The constants; the law against a measurement | Needed from the lab (section 10) |
| A commercial-code result for the same law and constants: one element in tension and compression, a bent strut, a ring crimped and released with its radial force against diameter | The three-dimensional form, the tangent through convergence, the element | Only if the lab can supply one. The most useful single reference |
| The solid law in uniaxial stress against the uniaxial law | One form against the other, as `Ogden truss` is held to the solid `Ogden` | Possible with nothing from outside |
| For the history foundation: FEBio's `viscoelastic` (`FEViscoElasticMaterial`, history at the material point; suite inputs `ma05`, `ma06`, `bp18`) | Commit, rollback on a cut step, restart, in an element and a run, against FEBio as everything else is | Possible now; the reason stage 1 is viscoelasticity |
| For every gradient: central differences of the run, at two steps and extrapolated, on steps converged tightly; the forward and the reverse sweep against each other; the cheaper route of 5.6 against the history sweep | The adjoint | As for the gradients that exist. Near a switch the differences are read as in 5.5 |

## 8. Staged plan

Each stage is a pull request of its own with its tests, and none starts before the one above it is merged. Stages 1 to 3 contain no nitinol and are useful without it.

| # | Piece | Done looks like |
| --- | --- | --- |
| 1 | History at hex8 integration points: committed and trial arrays, commit, rollback on a cut step, the State's reference, the restart record. First law: FEBio's `viscoelastic` around a solid model | Those of the suite inputs `ma05`, `ma06` and `bp18` that the coverage report then finds runnable, with FEBio's steps and iterations; a generated hex8 block, stress and displacement against a FEBio run at the tolerances of the other materials; a run with a cut step gives the result of the run without one; a restart continues to the same end state. CPU and GPU |
| 2 | The history adjoint in `run_gradient` (5.1, 5.2), with history through a static step | On a viscoelastic block of a few elements, three or more steps: every parameter (moduli, relaxation times, a load) against central differences of the run to 1e-6, static and dynamic. A smooth law, so no switch is involved. With the q lines left out the test fails |
| 3 | History in the forward sweep | Its columns against the adjoint of stage 2 contracted with a random weight, as in `tests/test_forward_sensitivity.py` |
| 4 | The uniaxial placeholder on the truss domain (remove `require_no_history` for trusses) | A truss cycled through a loop in a run reproduces `integrate`; gradients of a displacement with respect to all six constants and a load against differences away from switches; the one-sided cases of 5.5 each shown by a test that names the branch taken |
| 5 | The equations of the model transcribed from the papers and checked: uniaxial first. The placeholder's warning comes off or the law is corrected | A reader can put each line of the update beside an equation number; closed-form loop tests; a row in [beyond_febio.md](beyond_febio.md) and [deviations.md](deviations.md): "unverified: no FEBio equivalent", with the references used |
| 6 | The three-dimensional law at a material point: update, consistent tangent, custom adjoint if a local iteration is needed | Tangent against differences of the stress to 1e-9; uniaxial stress against stage 5; objectivity; tape gradients with respect to F, the constants and the committed state against differences; the same on a GPU |
| 7 | The law in hex8, then tet4 | `check_tangent` on a bent strut; a generated ring crimped by `normal displacement` and released, with its radial force against diameter showing two plateaus; the reference of section 7 if one has come |
| 8 | Use (a) on a generated public example: a ring released into a prestretched tube, smooth contact. The cheaper route of 5.6 with its test, and the history sweep | Gradient of the deployed diameters with respect to the tube's parameters and prestretch: both routes against each other and against differences. The tube's stiffness scale recovered from the model's own deployed shape by `levenberg_marquardt`. The singular values reported |
| 9 | Shape: `X` of a solid domain as a parameter (5.3). Independent of stages 1 to 8 | dR/dX against differences; the gradient of an output with respect to a morph of a generated strut through a solve |

Not in the plan: a fiber section and gradients for the beam (NT4); friction; a smoothed law (NT5); temperature dependence; fatigue criteria beyond writing the strains out; the open TPVR inputs with a superelastic frame, which follow stage 8 as an example once constants for a real alloy are in hand.

## 9. Decision points

| ID | Question | Proposal | For |
| --- | --- | --- | --- |
| NT1 | Is the first target for use (a) a solid frame (as the open inputs are) or a wire frame as beams? | Solid: it is what the public examples are and needs nothing past FEBio in the element | MJ |
| NT2 | Is the cheaper route of 5.6 wanted as a result in its own right, or only as a check of the history sweep? | Both: it is nearly free once stage 7 exists, and the test of 5.6 says when it may be used | MJ |
| NT3 | Which history law proves the foundation: FEBio's `viscoelastic`, or damage | `viscoelastic`: smooth, in the suite, and wanted by the fiber inputs anyway | MJ, Steve |
| NT4 | A fiber-integrated section and a form with gradients for the beam | Not now. Revisit if a target device is a wire frame; it is then two additions past FEBio (with BM2 of the beam note) | MJ, Jeff |
| NT5 | A smoothed form of the law for fits that cross a switch | Not until a fit shows the need, as the smooth chord law followed a measurement | MJ |
| NT6 | Linear or exponential kinetic rules; one modulus or two; symmetric or not | Linear, two moduli, asymmetry as a parameter that defaults to none: closed-form updates, and what section 2 says use (a) is sensitive to | MJ |
| NT7 | Would FEBio want a superelastic material, and under what name and parameter names? If so the input names here follow it, and FEBio becomes the reference | Ask once stage 5 has equations to show; until then names follow the papers | Jeff, Steve |
| NT8 | Where history lives: in the domain with a reference from the State (section 4) | As proposed; it also answers BM1 for materials | Warp team, Steve |
| NT9 | Two reverse passes over one recorded tape per step (5.2): is replaying a tape with different seeds the intended use, and is it as cheap as one pass each? | As proposed, measured at stage 2. The same question as G3 of the sensitivity note | Warp team |

## 10. What is needed from the user

1. **Nitinol constants and a test curve**: a uniaxial loop (loading and unloading) of the material of a device, at body temperature, with the alloy's plateau stresses, transformation strain and moduli. Public or publishable, since this repository is open; anything lab-private goes to the private repository with its fit.
2. **A reference solution**: any of the commercial-code cases of section 7, with the input and constants.
3. **The target device**: solid (laser-cut) or wire, which decides NT1 and NT4; and whether its crimp is one monotonic step followed by one release, which decides how far the cheaper route goes.
4. **One example of what a deployment gives as observations**: which points or diameters of the frame are seen, in what image, with what accuracy, and whether two pressures or two sizes are ever available. A description is enough; no patient data.
5. **A word on NT1, NT2 and NT3**, which set the order of the first stages.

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
- Zelonis CN, Maheshwari J, Wu W, Maas SA, Aslan S, Sunderland K, et al., Weiss JA, Jolley MA. Integrated open-source framework for simulation of transcatheter pulmonary valves in native right ventricular outflow tracts. Preprint (2025). [arXiv:2507.06337](https://arxiv.org/abs/2507.06337)

ASTM F2516 (tension testing of nickel-titanium superelastic materials) is a standard and is not indexed there; its designation is from memory and is to be confirmed when a test curve arrives.
