# Contact in the run

Template for discussion, November 28 and 29, 2026; December 1, 2026 (v0.10); December 3, 2026 (v0.11). Nothing here is settled.

**What changed from v0.10.** FEBio changed its contact potential: its commit `95d1998a` (develop, December 2, 2026, by Steve Maas) integrates the force and the stiffness over the reference surface (`Jw = m_J0 w` in `ElementForce` and `ElementStiffness`, with `m_J0` set in `FESurface::Init`), where 4.13.0 used the current surface Jacobian `m_Jt`, not differentiated, which Steve identified as a bug. The output traction is scaled by `m_J0 / m_Jt`, so it stays per unit current area. The OpenMP pragma on the element loop of `FEContactPotential::LoadVector` is commented out at that commit. The search, the gates, the constants and the pair multiplicity are unchanged. That answers decision K7: FEBio's own form now has reference weights, and so for a fixed set of pairs its force is the gradient of an energy and its stiffness the derivative of the force. This code follows. The `contact` choice has three values: `"febio-dev"`, FEBio's law since `95d1998a` (the default, FEBio's value, and what `**FEBIO` asks for); `"febio-4.13"`, the law of 4.13.0 unchanged, which `**FEBIO_4_13` includes and the comparisons with the stored references use; and `"smooth"`, unchanged. The value `"febio"` is refused with a message that names the two. The contact pressure of either FEBio law is the force of a point over its current weight, as FEBio's `m_tc`. FEBio's commit `a2a2bdac` (December 3, 2026) did the same for the edge-to-surface contact potential, and one value of `contact` governs both interfaces (section 9a).

Measured for this change (CPU), with FEBio develop built at `a2a2bdac` (MKL Pardiso, 8 threads), which has both fixes, and its references stored in `references/small_problems/febio_dev/` (`tests/test_contact_febio_dev.py`). The surface inputs were first compared with a build at `95d1998a`: the same agreement and counts, and the references of the two builds agree to 5e-12.

| Case | Iterations here / FEBio develop | Agreement with FEBio develop (relative to the largest value of each logged variable) |
| --- | --- | --- |
| `bk_contact_potential_patch` | 56 / 56, equal in every step | Reaction 7e-13, stress 3e-12 |
| `bk_contact_potential_w_tol` | 32 / 32, equal in every step | Reaction 7e-15, stress 7e-13 |
| `bk_contact_potential_ramped_kc` | 55 / 55, equal in every step | Reaction 8e-13, stress 2e-12 |
| `bk_two_step_contact` | 45 / 45, equal in every step | Reaction 7e-13, stress 3e-12 |
| `sh_self_contact_fold` | 106 / 101 (FEBio 4.13.0 against this code with the law of 4.13.0: 104 / 110) | Reaction 2e-12, displacement 4e-12 |
| `vl_fold_truss_chords` | 260 / 253, equal in every step to step 43 | Displacement 5e-11, stress 4e-10, contact area 1e-12 |
| `vo_fold_with_chords` | 106 / 101 | Contact gap and pressure 2e-12, contact area 2e-12, reactions 1e-12, spring forces 7e-13; nodal and element records 1e-8 |
| `bk_edge_on_plate` (edge-to-surface) | 35 / 35, equal in every step | Displacement and stress 2e-12 |
| `bk_edge_on_plate_r0_min` (the same with `R0_min` 0.65, generated for this) | 36 / 36, equal in every step | Displacement and stress 2e-12 |
| Suite `co62` | FEBio develop stops at time 0.9 (step 18, reformation limit; 4.13.0 completes the 20 steps), and so does this code. The 17 steps before: 54 / 54, equal in every step | Displacement 6e-8 (FEBio's plot file, single precision) |

The law of 4.13.0 against itself before this change: the same numbers (the tests that compare with the stored references now ask for it by name). The change of the default result, measured on November 30 with the weights alone switched (this code against itself): the largest displacement change at the end over the largest displacement is 1.0e-2 on the patch (94 iterations with the current weights, 56 with the reference ones), 1.0e-3 on the fold, 5.7e-3 on `vl_fold_truss_chords`, and 9e-16 on `bk_contact_potential_w_tol`; on `bk_edge_on_plate`, with the edge-to-surface law, 1.8e-2 (35 iterations against 47). The two forward valve models with the new law follow (Handoff O, stage B).

**What changed from v0.9.** FEBio's form is what a `contact potential` runs, again, on the rule agreed with Steve Maas in issue 70: an existing input is run as FEBio runs it, and a form that differs substantially has a name of its own. The smooth tier is asked for in one of two ways: the contact type `smooth contact potential` in an input, marked FEBio-Warp only; or `contact="smooth"` of a run, which the preset of this code includes (`--preset febio_warp`, `build_system(model, **FEBIO_WARP)`) and which runs every contact potential of an input as the smooth form without editing the input. A run says before it starts that the contact model is not FEBio's. The step rule (no node farther than `R_out` in one iterate) is off for FEBio's forms and stays on for the smooth one; `contact_step_limit="R_out"` turns it on for all. Where this note says "the default" below, it is the default of the version the paragraph was written for.

Measured for this change on December 1, 2026: the open mitral closure (44,646 unknowns, to time 0.02; the input asks for BFGS and sets `tangent_scale` 10), one run each. The machine has two Intel Xeon Silver 4110 (16 cores, 32 threads), 187 GB and Tesla P100 16 GB cards. This code: one P100 with the `cudss` solve and 4 CPU threads. FEBio 4.13.0 (`e4df3f8`): 8 CPU threads with MKL Pardiso, on a copy of the input with `laugon` written as 0, since it refuses the stored file's `PENALTY`. "Stops" is no convergence within the reformation limit at the smallest time step. Crossings are converged states with intersecting facet pairs, and the largest count in one state; none at the end in any run that completes.

| Contact form | Strategy | `tangent_scale` | Step rule | Outcome | Steps | Iterations | Wall, s | Crossings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FEBio 4.13.0 itself, on CPU | BFGS | 10 | none | stops at 0.0135 (error termination) | 394 | 7,098 | 2,631 | not counted |
| Smooth (`--preset febio_warp`) | BFGS | not applied | on | completes | 254 | 1,559 | 58 | none |
| Smooth | BFGS | 10 | on | completes | 469 | 4,660 | 103 | none |
| FEBio's | BFGS | not applied | off | completes | 528 | 15,997 | 841 | 16 states, 32 |
| FEBio's | BFGS | 10 | on | completes | 727 | 16,152 | 602 | 15 states, 30 |
| FEBio's, the damping tangent of FEBio 4.13.0 | BFGS | 10 | on | completes | 740 | 16,666 | 719 | 17 states, 30 |
| FEBio's | BFGS | not applied | on | stops at 0.0138 | | | 317 | |
| FEBio's (the default) | BFGS | 10 | off | stops at 0.0136 | | | 249 | |
| FEBio's, the damping tangent of FEBio 4.13.0 | BFGS | 10 | off | stops at 0.0135 | | | 283 | |
| FEBio's, the damping tangent of FEBio 4.13.0 | BFGS | not applied | off | stops at 0.0137 | | | 397 | |
| FEBio's | full Newton | 10 | off | stops at 0.0069 | | | 184 | |

FEBio itself does not finish this input: FEBio 4.13.0 ends in an error termination at time 0.0135, the time step cut five times with the reformation limit reached each time (the stored FEBio 4.9.0 run ends the same way). FEBio's form in this code stops in the same place in five of the eight combinations tried, the default among them, and earlier in one; in three it gets through, in about 16,000 iterations, and the step rule does not decide which. So the difficulty near 0.0135 belongs to that form of the law on this input, in both codes, and was not pursued. The smooth form with the exact tangent closes the valve in 58 s. The two codes do best with different settings, which is why the settings that suit this code are a preset that a run asks for ([deviations.md](deviations.md), section 0). The smooth form ends with a contact area of 74.0 where FEBio's form has 91.6 to 91.8: another model, as section 6 says.

**What changed from v0.8.** The smooth tier is what a run takes unless told otherwise: `build_system(model)` uses it, and `build_system(model, contact="febio")` gives FEBio's contact potential. The choice is per area and is made apparent as [deviations.md](deviations.md), section 0, describes. Every comparison with FEBio in this note was and is made with FEBio's form unless it says "smooth tier".

**What changed from v0.7.** Piece 10 is built: the smooth tier places more contact points on the facets that are large against `R_out`, which removes the facet crossings found in v0.7 at no cost in time, and every converged state now reports how many facet pairs intersect (section 6, "Do facets pass through each other?"). FEBio's form of the law can keep its pair list over iterates as an option ([linear_solve.md](linear_solve.md)).

**What changed from v0.6.** Three things, all in section 6. Gradients now go through the dynamic steps of a closure (the remainder of piece 6; detail in [sensitivity.md](sensitivity.md)). The contact code was profiled on the mitral run and made faster without changing a result (piece 9 in part; detail in [linear_solve.md](linear_solve.md)). And a check of whether leaflet facets pass through each other shows that they do, briefly, where elements are large ("Do facets pass through each other?"), which makes piece 10 a robustness item and not only a refinement.

**What changed from v0.5.** The first half of piece 7 is built: three smooth measures of contact that an objective for coaptation can use, with their gradients (`contact/objectives.py`). Their measurements are in section 6 under "Smooth measures for coaptation". Contact in the adjoint of one equilibrium solve (piece 6) was recorded in v0.5.

**What changed from v0.4.** Piece 5 of the plan in section 6 is built: a smooth tier of the contact potential, chosen by a setting, with FEBio's form still the default. Its measurements are in section 6 under "The smooth tier".

**What changed from v0.3.** The open mitral input now runs through leaflet closure to the end, and agrees with the FEBio results stored for it over the whole of FEBio's run. Two things made the difference, both a matter of following FEBio: its line search ([linear_solve.md](linear_solve.md)), and its default for excluding neighboring elements from contact, which the reader here had the wrong way round. What was tried on the way, what it showed, and the plan from here, piece by piece, are in section 6. The design of sections 2 to 5 is as it was.

**Results** (double precision; FEBio results stored before this code existed):

| Case | What it exercises | Agreement with FEBio |
| --- | --- | --- |
| `bk_contact_potential_patch` | Two hex8 blocks with surface meshes that do not match, pressed together, static, 20 steps | Reaction force and stress to 4e-13 |
| `sh_self_contact_fold` | A quad4 shell surface folded onto itself, static, 30 steps, with the contact settings of the open mitral input (`kc` 2, `R_out` 0.5, `w_tol` 0.6) | Reaction force to 4e-11, displacements to 6e-12 |
| Suite `co62` | The FEBio test suite's contact potential problem | FEBio's 20 steps and 85 iterations (observed equal), solution norm to 7e-8 |
| The open mitral input (`P2Prolapse_Mitral.feb`, FEBio model repository project 134): 7,200 quad4 shells, 100 chord springs, pressure, mass damping, dynamic (`rhoi` 0), leaflet self-contact | Closure of a valve, end to end | Runs to the end (time 0.02; 286 steps, 1252 Newton iterations, 8 minutes on a Quadro RTX 8000 with the `cudss` solve). Against the stored FEBio 4.9.0 run, which itself ends in an error at time 0.0135: contact starts at the same time (0.00304); the contact area at FEBio's last time is 90.2 against FEBio's 89.6 (summed from reference areas; FEBio sums current areas, and like for like it is 93.9 against 89.7, see [output.md](output.md#6-verification)); the first principal stress of every element of the six leaflet regions, at FEBio's 394 output times, differs by 0.5 percent in the median (root mean square over the elements, relative to the root mean square stress), and by more only in the first steps, where the stress is small. `examples/valve/mitral_closure.py` repeats the run and the comparison |

FEBio ran the mitral input with BFGS at `dtol` 1e-3 and a material tangent scaled by `tangent_scale` 10; this code ran full Newton with the exact tangent in this comparison (FEBio's strategy and tangent are options since: [linear_solve.md](linear_solve.md), section 6). The step sizes therefore differ, and the comparison interpolates this run in time. Agreement to half a percent is at the level those differences allow, and is not a statement about round-off.

Two details of the template that follow FEBio: the initial accelerations of a dynamic step are solved with the mass alone, without the contact stiffness, and contact forces are not counted in the nodal reaction forces. FEBio's contact area (the current area of the facets with a contact traction, per surface) is kept in the results per state as `results.surface[...]["contact area"]`; the reference area of the contact points with a nonzero force, which the tables of this note report, is `"reference contact area"` in `results.contact` ([output.md](output.md), section 6).

**Scope.** How the contact potential of pull request 1 ([contact.md](contact.md)) joins a run: where its points come from, how it sits among the terms, where its tangent goes, and when it is switched on. The law, the search and the gradients are in the contact note and are not restated. This closes open items 1 and 2 of the [integration note](integration.md).

## 1. Summary

- **Four connections were missing when this was written, and no new mechanics.** All four are built since (activation by step on November 28: [steps.md](steps.md), with `bk_two_step_contact` against FEBio). Points from the model's surfaces, the interface as a term, its blocks in a matrix of their own, and activation by step.
- **One change is asked of the contact draft**: its residual sign becomes FEBio's, as in every other term.
- **The structural pattern never changes.** The contact pattern changes with the pairs and is confined to a second matrix.
- **Two rules of the contact draft become rules of the Newton step**: no nodal move larger than `R_out`, and the projected tangent as a fallback. The first is built (the iterate is refused and the step is cut); the second is not.
- **Both application inputs set `w_tol` above zero.** The contact draft applies that gate per point pair and FEBio applies it per element pair. This summary first said that the element-pair mode was needed before an application could be compared with FEBio; the mitral closure has since been compared without it, to half a percent in stress (decision K3), and the element-pair mode is needed only for a match facet by facet. **The element-pair mode is built since November 30, 2026** (section 9 has what was measured): with FEBio's form of the law, `w_tol` and `R0_min` decide which element pairs are active, by the normal of the primary element, and every point pair of an active element pair is summed.

## 2. Where contact sits in one iteration

```mermaid
flowchart TB
    subgraph build["When the system is built"]
        pairs["Surface pairs of the model"] --> points["Contact points on each surface<br/><i>contact/points.py</i>"]
        rec["contact potential record"] --> params["from_febio_block<br/><i>contact/potential.py</i>"]
        points --> term["Contact term, one per interface"]
        params --> term
    end

    subgraph iter["Each Newton iteration"]
        upd["update: positions of points,<br/>pair search on the device<br/><i>smooth form: list kept with a margin</i>"] --> res["residual: pair forces to nodes"]
        res --> lin["linearize: pair blocks"]
        lin --> kc["Contact matrix<br/>pattern follows the pairs"]
        ks["Structural matrix<br/>pattern fixed"] --> sum["Sum, mask, solve"]
        kc --> sum
        sum --> guard{"Largest nodal move<br/>above R_out ?"}
        guard -- yes --> cut["Reject, cut the step"]
        guard -- no --> next["Next iterate"]
    end

    term --> upd
    step["Step driver<br/>which interfaces act in the step<br/><i>built for the contact potential</i>"] -.-> upd
    next --> conv["Converged: pairs frozen for the adjoint"]
    conv --> outs["Per state: contact area, pairs, energy,<br/>intersecting facet pairs;<br/>smooth measures for objectives"]
```

## 3. What FEBio does

From `FEBioMech/FEContactPotential.cpp`, `FESolidSolver2.cpp`, `FECore/FEModel.cpp` and `FEAnalysis.cpp` at `e4df3f8`.

| Item | FEBio |
| --- | --- |
| Ownership | The interface owns its two surfaces, its search grid and its law |
| Update | `FEContactPotential::Update` recomputes the surface points, rebuilds the grid with a cell size from `R_out`, and rebuilds the list of active element pairs |
| Force and stiffness | `ContactForces` and `ContactStiffness` in the solver loop over active interfaces after the domains and loads |
| Matrix profile | `BuildMatrixProfile` adds the active pairs to the global matrix profile |
| Activation | A contact interface declared inside a step is activated when the step starts and deactivated when it ends (`FEAnalysis::Activate`, `Deactivate`). One declared outside the steps is active throughout |
| Outputs | Per integration point of the primary surface, a gap: the distance to the first passing point of each element that no earlier point of the facet has found, the smallest of those, and zero for a point that finds no new element; so not the smallest pair distance ([output.md](output.md#32-gap-pressure-and-area-of-a-contact-potential), corrected November 29). The traction and its magnitude (the pressure). The contact area sums the current areas of the points whose traction is not zero |

What the application inputs ask of it:

| | Mitral closure | TPVR (file 3599) |
| --- | --- | --- |
| Interfaces | 1, a surface against itself | 3; the third is declared in step 2 |
| `kc`, `p` | 2, 4 | 150, 350 and 100; 4 |
| `R_in`, `R_out` | 0.2, 0.5 | 0.5, 1.5 |
| `w_tol` | 0.6 | 0.3 |
| `exclude_neighbors` | not set | 1 |
| `check_intersections` | not set | 0 |

## 4. Proposed

| Connection | Proposal | Why |
| --- | --- | --- |
| Points | Built from the model's `SurfacePair` records when the system is built, with `contact/points.py`. A pair may name part lists (`@part_list:Name`): the surface is then the boundary of the parts, as FEBio makes it ([model.md](model.md), section 4) | The contact draft already has points for quad and tri facets and tet4 surfaces. Only the route from a named surface is missing |
| Entries | A contact point moves with the `displacement` entries of its facet's nodes | The field table gives a shell node two entries. Contact forces go to the first. To confirm against FEBio's surface position for shells on `sh_self_contact_fold` |
| Term | The interface implements `Term`. `update` runs the pair search, once per iterate | The solver then treats contact like a domain or a load |
| Sign | FEBio's: the contact force is added to the residual as an external force | One convention for all terms (run path, point 3 for review) |
| Tangent | Contact blocks go into their own block matrix (`hessian_bsr` of the draft), which is added to the structural matrix before the solve | The structural pattern map stays valid for the whole run. Only the contact matrix is rebuilt when pairs change |
| Step rules | `solve_step` rejects an iterate whose largest nodal move exceeds `R_out` of any active interface, and falls back to the projected contact tangent when the full one does not give a descent direction | Both are stated in the contact note as rules the solver must apply |
| Activation | The step driver holds the list of active interfaces, switched at step boundaries as FEBio does | TPVR declares its third interface in step 2, its last step |
| Gates | Element-pair activation for `w_tol` and `R0_min`, as FEBio does it, for the reference tier. Built November 30, 2026 | Both applications set `w_tol` above zero |

**Alternative considered for the tangent.** One global matrix whose pattern is rebuilt whenever pairs change. It is simpler to describe and is what FEBio does. It discards the pattern map on every change of pairs, which on the device means a new sort of all blocks each time.

**A second alternative, for iterative solvers only.** Do not form the sum. Give the solver the two matrices as one operator. A preconditioner built from the structural matrix alone may then be reused across iterations. This is worth measuring and is noted in [linear_solve.md](linear_solve.md).

## 5. What Warp provides

| Piece | Use |
| --- | --- |
| `wp.HashGrid` | The pair search, already in the contact draft |
| `bsr_set_from_triplets` | The contact matrix from the pair blocks |
| `bsr_axpy` | The sum of the structural and contact matrices |
| `warp.optim.linear.aslinearoperator` | The two matrices as one operator, for the second alternative |

## 6. Initial explorations

| Explored | Result | Where |
| --- | --- | --- |
| The potential, pair search, tangent and gradients on small problems | Implemented and tested in the contact draft | Pull request 1, [contact.md](contact.md) |
| A FEBio `contact potential` record from the reader to contact parameters | Works on `bk_contact_potential_patch` | `tests/test_contact_from_model.py` |
| Contact parameters of the two application inputs | Section 3 | The input files |
| Contact inside a Newton step with domains and loads | Built as a first template; the small cases and suite `co62` agree with FEBio (results at the top of this note) | `contact/in_run.py`, `tests/test_contact_in_run.py`, `tests/test_febio_suite.py` |

### What closure of the mitral valve needed

The first template stopped converging on the open mitral input at time 0.005 of 0.02, as the leaflets met. The ingredients were then tried one at a time, each run limited to five to ten minutes on a Quadro RTX 8000 with the `cudss` solve. "Old exclusion" is the reader's wrong default (only an element against itself excluded).

| Run | Reached | Note |
| --- | --- | --- |
| Template as first written (full Newton, old exclusion) | 0.0050, stopped | Step cut to its minimum |
| Projected (positive semi-definite) contact tangent alone | 0.0048, stopped | No help by itself |
| FEBio's default exclusion of neighboring elements alone | 0.0071, stopped | The translation error mattered |
| FEBio's line search alone (old exclusion) | 0.0084 at the time limit | Still advancing |
| Line search and a step scaled so no node moves more than half of `R_out` in an iterate (old exclusion) | 0.0107 at the time limit | Still advancing; fewer step cuts |
| **Line search and FEBio's exclusion** | **0.02, the end** | 285 steps, 1259 iterations, 7 minutes. The line search shortened 585 of 2266 Newton steps |
| The same with the step also scaled to a tenth of `R_out` | 0.02, the end | 290 steps, 1924 iterations: more iterations, fewer step cuts (72 against 171) |
| The same without the normal test (`w_tol` 0) | 0.02, the end | 248 steps, 869 iterations, 3 minutes; but see below |

So the valve closes with what FEBio itself uses: its line search and its exclusion rule. The projected tangent, a step limit, and `tangent_scale` were not needed for this input, and are kept as options for harder ones (plan below). The stored FEBio 4.9.0 run of the same input ends in an error termination at time 0.0135, and FEBio 4.13.0 does not read the input as written (it rejects `<laugon>PENALTY</laugon>`); a run of FEBio 4.13.0 (built from source at `e4df3f8`, skyline solver) on a copy with that line written as `0` ended the same way as the stored run: an error termination after 394 converged steps, the last at time 0.0134945 (maximum reformations, then maximum retries), after 2 hours 19 minutes. A current build does not get further on this input.

### The normal test and a smooth alternative

`w_tol` is the piece of the contact law that is not smooth: it switches a pair on or off by the angle between the pair direction and the surface normal. For gradients through closure a law without such a switch is wanted (decision K4). Three variants of the mitral run, compared with FEBio the same way:

| Variant | Contact starts (FEBio: 0.00304) | Contact area at FEBio's last time, summed from reference areas (FEBio: 89.7, from current areas) | Stress difference, median | Steps, iterations, time |
| --- | --- | --- | --- | --- |
| `w_tol` 0.6, as the input | 0.00304 | 90.2 | 0.49 percent | 286, 1252, 7.8 min |
| `w_tol` 0, nothing in its place | 0 | 264 | 0.55 percent | 248, 869, 3.0 min |
| `w_tol` 0 and a reference-distance exclusion `R0_min` of 0.5 | 0.0001 | 201 | 0.5 percent | 249, 855, 2.9 min |
| The same with `R0_min` of 0.75, 1.0 or 1.5 | 0.00304 | 74.6, 73.8, 73.8 | 0.5 percent | 247, 856, 2.3 min |

Without any test, elements near each other on the same leaflet repel in the plane of the leaflet from the first step, because the mesh spacing (median edge 0.51) is about `R_out` (0.5): the stresses are barely affected, and the contact area is meaningless. Excluding pairs by their distance in the reference configuration, which is what the original formulation does for self-contact (Kamensky et al. 2018, their `R_self`; FEBio's `R0_min`), removes that without a switch that depends on the solution: contact then starts when FEBio's does, the stresses agree as well as with `w_tol`, and the run takes a third of the time, since the line search hardly has to act. The exclusion distance has a clear threshold on this mesh: at 0.5 (equal to `R_out`) in-plane pairs remain, and from 0.75 to 1.5 the result does not change. Its contact area is 17 percent lower than with `w_tol`, here and in FEBio, and the active pairs of the `w_tol` run at full closure, sorted by the distance between their two points in the reference configuration, say why:

| Reference distance | Active pairs | Contact area of the points they touch |
| --- | --- | --- |
| Below 0.75: nearby points of one leaflet | 268 | 17.5 |
| 0.75 to 3 | 6 | 0.3 |
| Above 3: points of opposing leaflets | 3,146 | 72.9 |

With the normal test, 268 pairs between nearby points of the same leaflet are active at closure, presumably where the leaflet is creased, and the contact area counts the 17.5 they touch. That is 19 percent of the reported contact area (90.7 here, summed from reference areas; 89.7 in FEBio, from current areas) and is not coaptation. The exclusion by reference distance removes exactly those pairs: what remains, 72.9, is the contact area of the smooth variant (73.8), and no pair is active between distances 1 and 3, so the threshold is not delicate on this model. Two consequences. For gradients, the smooth variant loses nothing that belongs to closure (decision K6). And as a measure of coaptation, the contact area that the model reports with `w_tol` is too large by about a fifth on this valve, which is a question for the FEBio team and for anyone who compares contact areas (question 5 of [deviations.md](deviations.md)).

### The smooth tier

`build_system(model)`, or `contact="smooth"` by name, runs the law without the normal test, with exclusion by neighbors and by a reference distance of 1.5 `R_out`, and with weights from the reference configuration (`contact/in_run.py`, `TIERS`). Since v0.8 it also places contact points by facet size (below, "Do facets pass through each other?"); the numbers of this table were measured before that, with FEBio's 2 x 2 points on every facet, and when FEBio's form was still the default. Since v0.9 the smooth tier is the default and FEBio's form is `contact="febio"`.

| Checked | FEBio's form | Smooth tier |
| --- | --- | --- |
| Contact force against minus the gradient of the contact energy, central differences along random directions at a state with contact (`sh_self_contact_fold`) | Off by 9 percent | Agrees to 2e-8 |
| Contact tangent against minus the derivative of the force, the same way | Off by 25 percent | Agrees to 1e-8 |
| Active pairs at the end of the two small cases | 6 and 24 | The same |
| Results on the two small cases | Agree with FEBio (top of this note) | Within 0.1 to 4 percent of FEBio's form; a different model |
| Newton iterations on `bk_contact_potential_patch` | 94 | 56 |
| The open mitral input: steps, iterations, time | 286, 1252, 7.8 min | 248, 857, 2.3 min when first measured; 77 s since the contact matrix follows the pair count and the pair list has a margin ([linear_solve.md](linear_solve.md), section 6) |
| The same: contact starts (FEBio: 0.00304) | 0.00304 | 0.00304 |
| The same: leaflet stress against FEBio, median | 0.49 percent | 0.49 percent |
| The same: contact area at FEBio's last time (FEBio: 89.7), summed from reference areas | 90.2 | 76.5, the part between opposing leaflets |
| The same, summed from current areas as FEBio sums it (measured November 29, [output.md](output.md#6-verification)) | 93.9 | 82.4 |

FEBio's form through 4.13.0 is not the derivative of an energy because its weights follow the current configuration and are not differentiated (decision K7; FEBio's commit `95d1998a` changes that, see "What changed from v0.10", and these measurements are of the earlier form). That costs Newton some iterations and makes no difference to the converged forward result, but an adjoint built on it would be wrong by the amounts in the first two rows. The smooth tier is exact in both, converges in fewer iterations, and gives leaflet stresses as close to FEBio's as FEBio's own form does here. It is the form the adjoint and the objectives of pieces 6 and 7 use: with it, gradients through a solve with self-contact match central differences to 7e-9 (`GradientThroughContactTests`), where FEBio's form gives gradients off by up to 7 percent.

### Smooth measures for coaptation

FEBio's contact area is the area of the contact points whose traction is not zero: a sum of step functions of the state. Its derivative with respect to a design variable is zero almost everywhere, so it is an output and cannot be an objective. `contact/objectives.py` adds three measures that can, each a scalar function of the displacements through the contact points and the pairs of the state:

| Measure | What it is | Smoothness with the smooth tier |
| --- | --- | --- |
| `contact energy` | The energy of the contact potential | Twice continuously differentiable |
| `contact force` | The sum over the pairs of the magnitude of the pair force: the force the contact carries, counted pair by pair | Once |
| `soft contact area` | The sum over the points of a t^2 / (t_0^2 + t^2), with a the area of the point, t the magnitude of its contact traction (FEBio's `contact pressure`) and t_0 a traction scale. A point counts in full well above t_0, by half at t_0, and not without contact | Once |

The traction scale decides what counts as contact, and belongs with any reported value. For a valve a fraction of the transvalvular pressure is the natural unit. As t_0 goes to zero the soft contact area becomes the reference contact area: FEBio's rule for the contact area, with the reference areas of the points and summed over both surfaces (`results.contact[...]["reference contact area"]`; FEBio's own value, from current areas per surface, is in `results.surface`). Gradients are given only with the smooth tier; with FEBio's form of the law the values are available and a gradient is refused, because the weights are not differentiated there and the normal test switches pairs at a nonzero force.

| Checked | Result | Where |
| --- | --- | --- |
| The soft contact area against the reference contact area as t_0 shrinks, with FEBio's form of the law, on the two small cases | Below it, growing, and equal to 1e-9 at t_0 of 1e-9 of the largest traction | `tests/test_contact_objectives.py` |
| The resultant of the contact forces on one of the two pressed blocks against the reaction force at the supports (which agrees with FEBio) | Equal to 1e-9 | The same |
| The `contact force` measure against that resultant | 11 percent above it: the pairs of a point spread about the normal, and the measure adds magnitudes | The same |
| The gradient of each measure in the displacements, against central differences along random directions, pairs selected again at each perturbed state | Agree to 1e-9 on both small cases | The same |
| The gradient of each measure with respect to the four material parameters of the shell, through the solve with self-contact, by the adjoint against central differences of the whole run | Agree to better than 1e-6 | The same |
| No contact | Value zero and gradient zero | The same |

On the open mitral input with the smooth tier (248 steps, 134 s with the `cudss` solve), evaluated at every converged state; the pressure P is 13.3:

| Time | Pairs | Reference contact area | Contact energy | Contact force | Soft contact area, t_0 = 0.01 P | 0.1 P | 0.5 P | P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0020 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.00304 | 12 | 0.51 | 0.057 | 2.9 | 0.50 | 0.41 | 0.25 | 0.17 |
| 0.0040 | 946 | 40.0 | 16.6 | 615 | 38.4 | 33.7 | 25.2 | 19.8 |
| 0.0050 | 3,318 | 116.4 | 49.8 | 2,029 | 112.7 | 103.6 | 85.0 | 68.2 |
| 0.0076 | 3,399 | 76.2 | 19.1 | 924 | 74.2 | 69.2 | 56.5 | 43.6 |
| 0.0136 | 3,369 | 76.6 | 18.7 | 891 | 73.9 | 68.2 | 55.6 | 42.9 |
| 0.0200 | 3,249 | 74.4 | 19.1 | 898 | 72.1 | 66.3 | 53.6 | 41.3 |

- **The leaflets overshoot as they meet.** At time 0.005 every measure is about one and a half to two and a half times its settled value, and from 0.0076 on they change by a few percent. An objective read at one time should be read after that, or averaged; this is the dynamics of the input, not of the measures.
- **Tractions at closure are of the order of the pressure**, as they should be: of the points in contact at the end, the median traction is 1.4 P, a quarter are below 0.66 P and a tenth below 0.11 P.
- **The traction scale matters by tens of percent.** At 0.01 P the soft contact area is 3 percent below the reference contact area, at 0.1 P 11 percent, at P 45 percent. The soft area at t_0 is close to the area of the points whose traction exceeds t_0 (66.3 against 67.0 at 0.1 P). A choice is needed, and 0.1 P is proposed as the starting point (decision K10).
- **Cost.** A value with its gradient in the displacements takes 2.8 ms on a Quadro RTX 8000 for this model (28,800 contact points). The gradient is nonzero at 698 of 14,882 entries: the nodes of the facets in contact.

Not built, and the second half of the piece (7b): a minimum over regions of the coaptation line by a smooth minimum, and a distance-based leak term. The second is needed for any optimization that starts from a valve that does not close: all three measures above are zero, with zero gradient, until contact starts. Also not built: the derivative of a measure with respect to the contact parameters themselves, which enter it directly and not only through the displacements (the remainder of piece 6).

### Do facets pass through each other?

The potential acts between contact points, which are the quadrature points of the facets (2 x 2 per quad4 by default). Where elements are larger than `R_out` a corner or an edge of one facet can pass between the points of another. FEBio has `check_intersections` for this (an edge against facet test that cuts the step); it is not built here. A detector was written as an experiment to see whether it happens: each quad facet split into two triangles, pairs of triangles that share no node tested with `wp.intersect_tri_tri` in double precision behind a `wp.HashGrid` on the centroids (7 to 12 ms per state for 14,400 triangles on the GPU). On the open mitral input with the smooth tier, at every converged state:

| Contact points per quad facet | Contact points | States with intersecting triangle pairs | Most pairs in one state | At the end | Run |
| --- | --- | --- | --- | --- | --- |
| 2 x 2 (FEBio's default rule) | 28,800 | 14 of 249, from time 0.0046 to 0.0051 | 33, over 24 triangles | 0 | 248 steps |
| 4 x 4 (FEBio's `higher-order` rule) | 115,200 | 0 of 246 | 0 | 0 | 245 steps, and roughly twice the time |

The crossings are between opposing leaflets (the two triangles of each pair are 23 apart in the reference configuration), in one place, during the overshoot as the leaflets first meet. The triangles involved have longest edges of 1.4 to 1.5, the largest of the mesh (median 0.86; `R_out` is 0.5), and the nearest two contact points there are 0.31 apart, well outside `R_in`: the facets cross between the points, and the potential does not see it. They separate again within 0.0005 of time, and the closed valve has none. With 16 points per facet it does not happen.

**Points by facet size, built.** The smooth tier now gives a quad facet whose longest edge is more than twice a spacing limit a regular sub-lattice of points at that spacing, in place of FEBio's 2 x 2 Gauss points; the other facets keep FEBio's rule and FEBio's points (`contact/points.py`, `quad_facet_points_by_size`; the setting is `SMOOTH_POINT_SPACING` in `contact/in_run.py`, in units of `R_out`). The weights of a facet sum to its area under either rule. The same run for four settings, with the intersection count now taken from the results of the run:

| Largest point spacing | Facets refined, of 7,200 | Contact points | States with intersecting facet pairs | Steps, iterations, time | Leaflet stress against FEBio, median | Contact area at FEBio's last time |
| --- | --- | --- | --- | --- | --- | --- |
| None (2 x 2 everywhere) | 0 | 28,800 | 14 of 249 (33 pairs at most) | 248, 857, 78 s | 0.49 percent | 76.5 |
| **1.0 `R_out`** | 1,171 to 3 x 3 | 34,655 | **0 of 246** | 245, 814, 70 s | 0.55 percent | 76.3 |
| 0.75 `R_out` | 2,320 to 3 x 3, 406 to 4 x 4 | 45,272 | 0 of 246 | 245, 808, 72 s | 0.71 percent | 77.3 |
| 0.5 `R_out` | 6,063, up to 5 x 5 | 88,736 | 0 of 246 | 245, 792, 75 s | 0.73 percent | 78.8 |

Refining only the facets whose longest edge is more than twice `R_out` (a sixth of them, a fifth more points) is enough to remove every crossing on this input, and the run is no slower: Newton needs fewer iterations. That is the setting. Finer settings add points without a further effect on crossings, and move the result a little further from FEBio's, whose model has the coarse points. FEBio's form of the law (`contact="febio"`) is unchanged and keeps FEBio's rule.

**The check, corrected.** The detector first used `wp.intersect_tri_tri`, which has a tolerance for triangles in one plane and reports two nearly coplanar triangles that lie beside each other without touching. On the fine public FINESSE inputs (facets of 0.15) that gave counts of 4 and 8 in isolated states, for two triangles of neighboring quads on one face of a leaflet, and FEBio's own result for the same input gave the same counts: false alarms, found in the work on FINESSE. The test is now exact: a pair counts when an edge of one triangle passes through the inside of the other, with its ends strictly on opposite sides of the other's plane. A facet listed twice (an input that names one set of facets as two surfaces) is tested once. The numbers of the table above are unchanged with the exact test (14 of 249 states and 33 pairs with 2 x 2 points; none with points by size), so those crossings are real.

**The check, built.** `contact/intersections.py` holds the detector, and the results of every converged state carry `intersecting facet pairs` for each interface, in both tiers. It is a count and does not act on the solution; `check_intersections` in an input is still refused. `examples/valve/mitral_closure.py` prints it.

So on this input the default rule is too coarse for the largest elements, for a short time, and the result recovers. It was not visible in the comparison with FEBio, which presumably has the same crossings with the same rule (not checked; FEBio's run of this input has `check_intersections` unset). What follows from it:

- Piece 10 (contact points finer than the mechanics rule) was needed for robustness, and is built as above for the smooth tier.
- The detector is cheap enough to run at every converged state, and does. It is the first half of `check_intersections`; cutting the step on a crossing, as FEBio does, is not built.
- A question for the FEBio team is added to [deviations.md](deviations.md) (question 6).

### One surface under two names

Found on the public FINESSE HLHS input (FEBio model repository, project 137) by the work on that method, before the smooth tier became the default: the smooth tier started that run with large contact forces at time zero. The input writes leaflet self-contact as two surfaces, primary and secondary, over the same 3,020 facets. This code treated two surface names as two bodies and applied the exclusion of neighbors and of pairs close in the reference configuration only within a body, so 27,595 point pairs within one leaflet were left in (274 of them inside `R_in`). FEBio excludes an element pair by the nodes the two elements share and by `R0_min` whichever surface each is listed under (`FEContactPotential::BuildNeighborTable`, `Update`), and its normal test removed the same pairs in FEBio's form of the law here, which is why the comparisons with FEBio did not show it. The search now follows FEBio's rule; between two surfaces that share nodes the smooth tier's reference distance applies as within one. The fold case written with two surface names gives the same run as with one, in both forms. Two separate bodies are unaffected. The lesson for the default: the smooth form has no normal test to hide a pair that should not be there, so its exclusion rules carry more weight, and a new kind of input is worth a look at the pairs of its reference state.

With the fix, that input was run again to the end in both forms, in the work on FINESSE (with its enforcement terms and its cuDSS wrapper, which were on a branch then and are on `main` now, [shape_enforcement.md](shape_enforcement.md); the numbers are from that work and were not re-measured for this note). The input is `FINESSE_HLHS.feb` of project 137 with a capped time step (`dtmax` 1e-5); FEBio 4.13.0 with Pardiso on 8 threads takes 1,039 steps and 3,744 iterations with no failed step, in 573 s.

| | Steps, iterations, failed steps | Time | Final state against FEBio, 3,171 leaflet nodes: median, 95th percentile, largest | Intersecting facet pairs |
| --- | --- | --- | --- | --- |
| FEBio's form, before the fix | 1,160, 7,048, 134 | 554 s | 0.0035, 0.0131, 0.031 mm | |
| FEBio's form, with the fix | 1,000, 3,612, 0 | 194 s | 0.0030, 0.0092, 0.025 mm | 0 in every state |
| The smooth form, with the fix | 1,000, 3,472, 0 | 159 s | 0.0030, 0.0101, 0.034 mm | 0 in every state |

Displacements there reach 9.9 mm, and the median first principal strain is 0.2125 in both forms against FEBio's 0.2124. So the pairs that should not have been there were also what made FEBio's form fail a step in nine on this input, and with them gone the smooth form is as close to FEBio as FEBio's own form, a little faster, with fewer analyses of the matrix. This is the second full valve run of the smooth form, after the open mitral input, and the one that was awaited before it became the default.

The two larger inputs of the same project were then run in both forms with the fix, in the same work (capped time step, about 1,000 steps each; the same caveats):

| Input | Form | Steps, iterations, failed steps | Time | Against FEBio's final state: median, 95th percentile, largest |
| --- | --- | --- | --- | --- |
| Mitral (16,371 leaflet nodes compared) | FEBio's | 1,000, 3,637, 0 (40 failed steps before the fix) | 769 s (1,164 s before) | 0.0022, 0.0104, 0.0238 mm |
| | Smooth | 1,000, 3,528, 0 | 628 s | 0.0044, 0.0148, 0.0650 mm |
| CAVC (17,111 leaflet nodes compared) | FEBio's | 1,036, 4,347, 16 (15 before the fix) | 693 s | 0.0054, 0.0184, 0.0808 mm |
| | Smooth | 1,037, 4,314, 14 | 631 s | 0.0056, 0.0189, 0.0711 mm |

FEBio 4.13.0 with Pardiso on 8 threads takes 2,862 s for the mitral input and 3,310 s for the CAVC input (displacements up to 19 mm there; the median first principal strain is 0.1725 in FEBio and in FEBio's form here, 0.1726 in the smooth form). On these two inputs the smooth form is a tenth to a fifth faster than FEBio's form and takes about half the analyses of the matrix. On the mitral input it is a little farther from FEBio's final state than FEBio's own form is (0.015 against 0.010 mm at the 95th percentile, with displacements up to 8.9 mm). The failed steps of the CAVC input (no convergence in 15 reformations, in the last quarter of the run, each recovered by a cut) are in both forms, so neither the pairs the fix removed nor the normal test explains them. What the two forms share there is the enforcement term of that method late in its penalty ramp, which was not part of this repository when these runs were made (it is now: [shape_enforcement.md](shape_enforcement.md)) and is where its authors are looking. FEBio passes the same stretch without cutting a step, by reforming the stiffness within the step 26 times (its quasi-Newton update limit); full Newton with a step cut is what this code had for these runs and still has by default; FEBio's quasi-Newton strategy is an option since, `nonlinear="input"` (decision L6 of [linear_solve.md](linear_solve.md)), and these runs were not repeated with it. The counts of intersecting facet pairs first reported for these runs were the false alarms described above. With the exact test the mitral input in the smooth form has none: all 18 states the first test had flagged were saved and counted again, and each gave zero, with the nearest contact points of the list never closer than 0.34 (`R_in` 0.2, `R_out` 0.5). Only the flagged states were counted again, not all 1,000. FEBio's own states that were tested exactly gave zero as well.

The HLHS input was also run once without naming a contact form, to exercise the default: 1,000 steps and 3,472 iterations, as with `contact="smooth"` given by name, no failed step, no intersecting facet pairs, and no pairs acting in the undeformed state.

### The plan from here, piece by piece

Each row is one package of work with its own tests and note entry, in this order. Nothing later is started before the one above it is settled.

| # | Piece | Package | What it is | Checked against |
| --- | --- | --- | --- | --- |
| 1 | Line search | `solvers/nonlinear` | FEBio's, as written. Done | Suite `sh56`, `sh58`, `di03`, `sh06` |
| 2 | Exclusion default, contact outputs | `contact` | FEBio's default; contact area, pairs and energy in the results. Done | Suite `co62`; the mitral contact area |
| 3 | The mitral closure as a kept comparison | `examples`, verification | `examples/valve/mitral_closure.py`. Done; a test in the comprehensive tier on a GPU would need the `cudss` solve to be affordable | FEBio's stored stresses and contact area |
| 4 | Element-pair `w_tol` with FEBio's ordered activation | `contact` | FEBio activates a whole element pair when one point pair passes, tested from the primary side only. Needed for a facet-level match with FEBio; not needed for the agreement above. Built November 30, 2026: one kernel over the pair list that, for each point pair, tests the two ordered pairs of its elements by FEBio's rule and writes how often the pair is summed (0 or 1 between two surfaces; 0, 1 or 2 in self-contact, where each direction is active by its own normals). The list then holds every point pair in range that topology does not exclude | `tests/test_contact_element_pairs.py` (forces against FEBio's two loops written out on the host; hand-built facets where the two rules differ); `bk_contact_potential_w_tol` against FEBio. The three stored `w_tol` 0.6 cases give identical results under both rules |
| 5 | The smooth tier | `contact` | No normal test; exclusion by neighbors and reference distance; reference weights so that an energy exists and the tangent is its exact second derivative. A different, documented model, chosen by a setting. Done | Force and tangent against central differences; the mitral run against FEBio and against FEBio's form |
| 6 | Contact in the adjoint | `sensitivity`, `contact` | Pairs frozen at the converged state; the contact tangent in the adjoint matrix. With piece 5 the frozen-pair adjoint is exact, since pairs enter and leave at zero force and zero stiffness. Done for one equilibrium solve: on `sh_self_contact_fold` the gradient of a displacement with respect to the four material parameters matches central differences to 7e-9 with the smooth tier, and is off by up to 7 percent with FEBio's form. No new code was needed: the adjoint already solves with the system matrix, which carries the contact tangent. Done since for the dynamic steps of a closure: the reverse sweep of [sensitivity.md](sensitivity.md) gives the gradient of the soft contact area at the end of the open mitral run with respect to all 161 parameters in 34 to 46 s, a third to a half of the forward run, and agrees with central differences of whole runs to 6e-4 for a leaflet parameter. A static adjoint at the end state was tried first and is not usable on this input: the valve is still moving at the end (largest nodal speed 223), and a static Newton step from there moves a node by 9.5 for a residual of 0.05 percent of the loads, so the static stiffness has very soft modes. Done since for `kc` (section 9 has the limit for outputs that read the tractions). Still to do: gradients with respect to the radii and the exponent | Central differences on `sh_self_contact_fold` (done) and on a leaflet patch |
| 7 | Objectives for coaptation | `contact`, output | Smooth measures in place of the step-function contact area. Done (7a): contact energy, the sum of the pair forces, and a soft contact area by traction, with gradients in the displacements and through a solve. Still to do (7b): a minimum over regions by a smooth minimum, and a distance-based leak term that has a gradient before contact starts | Limits against FEBio's contact area (done); gradients against central differences (done) |
| 8 | Robustness options | `solvers/nonlinear`, `contact` | The step scaled to a fraction of `R_out` when pairs are close (Kamensky's limiter); the projected contact tangent when the direction is not a descent direction; `tangent_scale` and BFGS for FEBio's iteration path (both built: `material_tangent="febio"`, `nonlinear="input"`) | A harder closure than this input; FEBio's iteration counts |
| 9 | The linear solve with a changing pattern | `solvers/linear`, `contact` | Done in part: the contact matrix sized to the pairs in hand (52 ms to 0.8 ms per call), and a pair list with a margin for the smooth tier, kept over iterates so that the pattern stays (401 analyses to 192). The mitral run with the smooth tier went from 134 s to 77 s with identical results. On the solver side, cuDSS on a pattern that only grows and with factors reused across solves (`cudss-padded`, `cudss-reuse`; [linear_solve.md](linear_solve.md), section 6). Still to do: refill in place of reassembly, one merged pattern per list, the symmetric factorization where the tangent is symmetric, the transpose solve for the reverse sweep ([linear_solve.md](linear_solve.md), section 6) | Time per step on the mitral run; identical iterations and results |
| 10 | Contact points finer than the mechanics rule; a check for intersections | `contact` | Done for the smooth tier: facets whose longest edge is more than twice `R_out` get a sub-lattice of points (a fifth more points on the open mitral input), and every converged state reports its intersecting facet pairs. With FEBio's 2 x 2 points everywhere, facets of opposing leaflets crossed in 14 states of the closure; with points by size, in none, at no cost in time. Still to do: cutting the step on a crossing (`check_intersections`); triangles by size | Intersecting facet pairs over the mitral closure (done); a convergence study on the fold case |


## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| K1 | Residual sign of the contact term | (a) FEBio's, as every other term. (b) The sign the contact draft documents | (a). Already point 3 for review in the run path note. Built as (a) for the term of a run (`contact/in_run.py`); the term of the contact draft keeps (b). Still open | Steve |
| K2 | Where contact blocks go | (a) Their own matrix, summed with the structural one. (b) One matrix, pattern rebuilt when pairs change. (c) Two matrices as one operator | (a) to start; measure (c). Built as (a), still open; (c) is not measured | Warp team, Ryan |
| K3 | The `w_tol` and `R0_min` gates | (a) Per element pair, as FEBio. (b) Per point pair, as the contact draft | (a) for the reference tier, since both applications set `w_tol` above zero. (b) may remain the faster tier. Evidence since: with the per-point-pair form the mitral run agrees with FEBio to half a percent in stress and one percent in closed contact area, so (a) is needed for a facet-level match and not for closure (piece 4 of the plan). (a) is built for FEBio's form in a run since November 30, 2026; the smooth tier is unchanged | Steve |
| K4 | Contact and gradients | The pair list and the gates are not differentiable. Gradients hold the pairs fixed at each converged state | As the contact note states. It records that the energy is twice continuously differentiable in the positions at `w_tol` 0; above zero the gate adds switches | Warp team, Steve |
| K5 | Line search | (a) Add it with contact. (b) Rely on the `R_out` step limit and step cuts | (a), done: FEBio's line search is in the Newton step ([linear_solve.md](linear_solve.md)). With it and FEBio's exclusion rule the open mitral input closes; without it the run stalls at time 0.005 | Steve |
| K6 | The self-contact exclusion for the smooth tier | (a) FEBio's normal test `w_tol`, a switch that depends on the solution. (b) Exclusion by neighbors and by reference distance only (`R0_min`, Kamensky's `R_self`), which does not depend on the solution. (c) A smooth weight on the normal in place of the switch | (b) for the tier used for gradients, (a) for comparisons with FEBio; built so, as the setting `contact="smooth"` with a distance of 1.5 `R_out`. On the mitral input (b) with `R0_min` from 0.75 to 1.5 starts contact when FEBio does and matches its stresses, with a contact area 17 percent lower, which is the self-interaction of creased leaflets that the normal test lets through and not coaptation (section 6); the distance needs a rule tied to the mesh spacing and `R_out` (here 1.5 times `R_out` was enough and `R_out` was not) | Jeff, Steve, Warp team |
| K7 | Contact weights | (a) Current-area weights that are not differentiated, as FEBio (then the tangent is not the derivative of the force, and no energy exists). (b) Reference weights, as the original formulation (then there is an energy and the tangent is its second derivative) | Answered on December 2, 2026: (b). Steve Maas identified (a) as a bug and FEBio develop has (b) since its commit `95d1998a`. Built so on December 3: `contact="febio-dev"` (the default) has reference weights, and its force is the gradient of the energy to 2e-8 and its tangent the derivative of the force to 6e-9 on the fold case (`test_force_is_the_gradient_of_an_energy_and_the_tangent_its_derivative`); (a) stays as `contact="febio-4.13"`, off by 22 and 27 percent there. The edge-to-surface potential of FEBio still has (a) | Steve, Jeff |
| K8 | The step limit | (a) Reject a step in which a node moves more than `R_out`, as now. (b) Scale the increment so that no node moves more than a fraction of `R_out` when pairs are close, as the original formulation does | Keep (a) as the guard. Try (b) with a fraction of 0.1 to 0.25 on a harder closure: on this input it traded step cuts for iterations and was not needed | Steve |
| K9 | The reference for valve closure | The stored FEBio 4.9.0 run of the open mitral input ends in an error at time 0.0135, and FEBio 4.13.0 rejects the input as written | Answered in part on November 28: FEBio 4.13.0 on the input with `laugon` written as `0` ends in the same error at time 0.0135 (section 6). To ask the FEBio team: whether that is known, whether settings exist with which FEBio completes it, and for a closure input with a completed run. Until then the comparison covers times up to 0.0135 | Steve, MJ |
| K10 | The measure of coaptation used as an objective | (a) The contact energy. (b) The sum of the pair forces. (c) A soft contact area with a traction scale t_0. All three are built | (c) with t_0 a tenth of the transvalvular pressure, reported with the value, where an area is what is meant; (b) where the load carried by the coaptation is. To settle with the people who read contact areas clinically: what traction should count as contact, and whether an area per region is the better target | MJ, Jeff |

## 8. Verification

FEBio test suite first (commit `986005f`), then small inputs for what the suite lacks.

| Input | Source | What it exercises |
| --- | --- | --- |
| `co62` | Suite | Two hex8 elements, `contact potential`, `w_tol` 0, `max_ups` 0. The only suite problem with this contact type |
| `bk_contact_potential_patch` | `references/small_problems` | Two hex8 blocks pressed together, `w_tol` 0 |
| `bk_ring_in_tube` | `references/small_problems` | A ring against a tube, `w_tol` 0, with a prescribed deformation and a material parameter on a load curve |
| `sh_self_contact_fold` | `references/small_problems` | 54 quad4 shells folded onto themselves, `w_tol` 0.6. Runs with element-pair activation; the test per point pair gives the same pairs on it |
| `bk_contact_potential_w_tol` | `references/small_problems`, added November 30, 2026 | The two blocks of `bk_contact_potential_patch` with `w_tol` 0.97: most point pairs fail the normal test on their own while their element pair is active. Reaction force and stress agree with FEBio 4.13.0 (`e4df3f8`) to 1e-12 with element-pair activation; with the test per point pair the run does not converge at time 0.35 |
| `bk_two_step_contact` | `references/small_problems` | Two hex8 blocks; the interface is declared in step 2. Activation by step ([steps.md](steps.md)) |

`co62` and the first two small inputs can be compared with FEBio as soon as contact is a term. They are static and use only elements the run path has. The suite has no contact potential problem with shells, self-contact or more than one interface, which is why the small inputs stay.

### Forward valve models with the dev law (December 3, 2026)

Run once each, not held by a test (the inputs of project 134 are not stored here). `tangent_scale` 1 in every run: the FEBio runs used a copy of the published file with that one value changed, and FEBio-Warp the same copy. That setting may be what slowed FEBio dev on `P2Prolapse_Mitral`; it was not run with the published value. FEBio dev refuses `<laugon>PENALTY</laugon>` in the contact potential block of `P2Prolapse_Mitral.feb` (its commit be761a8a1 gave each interface its own `laugon`; see also [verification.md](verification.md), "Initial explorations"), so the copy run on both sides has `0` there, the value of `PENALTY`; the potential does not use it.

- FEBio dev at `a2a2bdac`, MKL Pardiso, 8 threads on a CPU. Its contact force loop runs on one thread at this commit (the `#pragma omp` of `FEContactPotential::LoadVector` is commented out).
- FEBio-Warp at this branch, `--preset febio_warp` with the contact value as listed (the input's BFGS, the exact material tangent, cuDSS), on a Tesla P100 (Warp 1.20.0, cuDSS 0.8.0, nvmath-python 1.0.1). Each run stopped itself after 5 minutes of wall time, setup included, and wrote the states it had reached; kernels were compiled beforehand.

`P2Prolapse_Mitral.feb`, one dynamic step to time 0.02:

| Run | Contact | Outcome | Time reached | Time steps | Iterations | Wall time |
| --- | --- | --- | --- | --- | --- | --- |
| FEBio dev | its own | Stopped by hand, still converging slowly (40 failed time steps, retried) | 0.01389 | 326 | 8,996 | 4,134 s |
| FEBio-Warp | `"febio-dev"` | Stopped at 5 minutes | 0.01325 | 260 | 5,533 | 300 s |
| FEBio-Warp | `"smooth"` | Completed | 0.02 | 254 | 1,559 | 76 s |

- `"febio-dev"` against FEBio dev: the same 260 step times (failed steps and retries included) and the same iterations in every step. At time 0.01325 the largest displacement difference is 2e-8 of the largest displacement and the chord forces are the same, both at the precision of the plot file.
- `"smooth"` against FEBio dev at time 0.01353: displacement 1.4 % of the largest, chord force 0.9 % of the largest.
- Leaflet first principal stress, median and 95th percentile, and largest chord force: FEBio dev at 0.01353, 248.7, 654.3, 239.18; `"febio-dev"` at 0.01325, 248.6, 654.3, 239.18; `"smooth"` at 0.02, 256.3, 649.8, 238.40.
- With the 4.13.0 law both FEBio and this code stop near time 0.0135 on this input as published. FEBio dev passes that point, slowly; the FEBio-Warp run stopped at its 5 minutes just before it.

`Dilation_Mitral.feb`, FEBio dev only: completed to time 0.01 in 119 time steps, 1,356 iterations, 199 stiffness reformations and 325 s; contact area at the end 95.25 (FEBio's log record). FEBio 4.13.0 completed the file as published (`tangent_scale` 10) in 118 time steps and 196 s, with contact area 94.0 ([valve_workflow.md](valve_workflow.md), section 7).

## 9. Gradients

Unchanged from the contact note: the pair list is frozen at the converged state and the potential is differentiated through it. `kc` of an interface is a parameter of the system (`"interface name.kc"`, a device array of one number), differentiated through the residual by the tape like any other; a load curve on `kc` is a factor passed beside it, which FEBio's law allows exactly because `FEContactPotential::Update` derives its constants from the current `kc`, so the whole law scales with it (at `kc` <= 0 the interface does nothing, as in FEBio). On `bk_contact_potential_ramped_kc` (the two blocks of `bk_contact_potential_patch` with `kc` rising from 0.5 to 2.5 times its value) the reaction force and the stress agree with FEBio to 1e-10 and the 93 iterations are FEBio's; with the smooth form the adjoint gradient of a displacement with respect to `kc` agrees with central differences to 1e-6 (`tests/test_parameter_load_curves.py`). An output that reads the tractions (the measures of `contact/objectives.py`) depends on `kc` directly too, and that direct part is not wired in the adjoint: its `kc` entry is then wrong and is not to be used. `CoaptationMeasures.output` warns of it and names the parameter (`direct_parameters`); the gradients with respect to the other parameters are complete. The radii and the exponent are not parameters yet; that is the remainder of piece 6. Gradients through a change of pairs are reserved.

## 9a. The edge-to-surface contact potential (built November 30, 2026)

FEBio's `edge-to-surface contact potential` (`FEEdgeToSurfaceContactPotential`, a surface constraint of the Constraints section: an `<Edge>` of the mesh against a surface) is a term of the run path, `contact/edge_to_surface.py`. Its weights follow the value of `contact`, as for the contact potential between surfaces: with `"febio-dev"` (the default) those of the reference configuration, half the reference length of a segment and the reference Jacobian of a facet at its nodes, as FEBio develop since its commit `a2a2bdac` (December 3, 2026); with `"febio-4.13"` the current ones of 4.13.0. That commit changed three other things, followed with `"febio-dev"`: `R0_min` is a distance (4.13.0 compared its square with it; question 21, answered), built per element pair with the segment as the primary element (`element_gate`); FEBio warns that `w_tol` is ignored, which it is here too; and a point pair of an active element pair at zero distance makes FEBio throw `NegativeJacobianDetected` and cut the step, which here is the status `NEGATIVE_JACOBIAN` from `update` (the pair list never holds coincident points, so the check queries the search's grid). The edge points' traction (an output in FEBio) has no counterpart here, so its new scaling changes nothing. With reference weights the `kc` gradient agrees with central differences to 4e-9 (1.6 percent with `"febio-4.13"`). It is assembled from what the contact potential between surfaces already has: points, one class of pairs, the search at every update, the law, the tangent in a matrix of its own.

| Item | FEBio, as read and as run | Here |
| --- | --- | --- |
| Edge points | The two nodes of each line2 element, weight 1, Jacobian half the current length (`FE_LINE2NI`) | `segment_points(rule="nodal")` |
| Facet points | The nodes of each facet, with the current Jacobian there (`FE_QUAD4NI`, `FE_TRI3NI`): a surface constraint has nodal integration on its surface. This is not what the contact potential between surfaces has, and was found by comparing with a FEBio run | `quad_facet_points(rule="nodal")`, `tri_facet_points(order="nodal")`, both added |
| Exclusion | None, neighbors included | `exclusion="none"` |
| `w_tol` | Declared, not used | No effect; the coverage report says so |
| `R0_min` | Compared with the squared reference distance (question 21 of [open_questions.md](open_questions.md)) | Refused above zero |
| Law, force, stiffness | Those of the contact potential, every point pair in range once | The same kernels |

**Measured.** `bk_edge_on_plate` (added: the edge of a bar of hex8 pressed onto a plate, the edge nodes free): FEBio's 47 iterations; displacement of every node to 1e-12 and stress to 2e-12 of the largest value, against FEBio 4.13.0 (`e4df3f8`), on CPU and on a Tesla P100. One edge element against one facet: the force equals FEBio's sum over the point pairs written out on the host (1e-13), and the tangent equals central differences of the force at fixed weights (1e-6). `tests/test_edge_to_surface.py`.

**Gradients.** `kc` is a parameter of the system. Its adjoint gradient is approximate, 2 percent on this case: FEBio's law has the current lengths and areas as integration weights and does not differentiate them. The contact potential between surfaces has a smooth form with reference weights for exact gradients; this interface has FEBio's form only. A smooth form of it is a decision for MJ.

**Not built.** `R0_min` above zero; `kc` on a load curve. FEBio's other edge interface, `edge-to-surface sliding contact`, is built in `contact/edge_to_surface_sliding.py` ([contact.md](contact.md), "Edge-to-surface sliding contact (FEBio's form)").

## 9b. Against a rigid surface that the input moves (December 4, 2026)

The nodes of a rigid body that the input moves are prescribed, and FEBio moves K times their increment to the first right-hand side of a time step (`FERigidSolver::RigidStiffnessSolid`, as for any prescribed component). The contact potential keeps its tangent in a matrix of its own with the prescribed columns zeroed (`contact_matrix`), and that part was left out of the first right-hand side. It shows only in a time step that starts with pairs between a free node and a moved one. `apply_own_tangent` of the contact potential and of the edge-to-surface contact potential now adds it, from the tangent formed again at the start of the step, unmasked.

Found and compared on `cp_strip_moved_block` (references/small_problems, `generate_clip.py`): a shell strip clamped at one end under a small pressure, and a rigid block lifted and turned into it and back, kc 0.1 (at the 2 of the valve FEBio does not get past the first step with contact on this soft strip). Before the change the iterations agreed with FEBio develop to step 2 and differed from step 3, the first that starts with pairs (15 against 12), and the run failed in step 18. After it, with `"febio-dev"`: FEBio develop's iterations in each of the 20 steps (174), displacement and stress to 1.5e-12 and 1.2e-11 of the largest value, on CPU and on a P100. The smooth form completes on FEBio's times (one step cut where contact starts); the tip displacement is within 0.04 of FEBio's (largest 3.1), the largest nodal difference is 10.6 percent of the largest displacement and the stress difference 1.8 times the largest stress (3 kPa), both at the top of the lift, where the strip wraps the block and the two laws spread the contact force differently (`tests/test_contact_moved_rigid.py`). `Dilation_Mitral.feb`, whose second contact potential acts between a leaflet and the posterior arm in the last time step, still passes its test against FEBio develop.

## 9c. On a rigid body with unknowns (December 4, 2026)

Refused by the coverage report until then. FEBio assembles the force of a contact potential, and of the edge-to-surface potential, with `FEGlobalVector::Assemble(lm, fe)`, which skips the negative equation numbers of rigid nodes, so the force never reaches a body with unknowns; the stiffness does, through `FERigidSolver::RigidStiffnessSolid`. Followed: the two terms drop their force on the nodes of such a body (`add_force_off_rigid_nodes`, `contact/in_run.py`). Compared on `cp_strip_joined_block` (the block of 9b free, turned by a revolute joint): FEBio develop's iterations in all 20 time steps, the log within 1.5e-12 and 7.2e-12; and on stage a of the mini clip, where a contact potential acts on an arm. Without the drop the case leaves FEBio in the first time step with contact. Question 31 of [open_questions.md](open_questions.md) asks FEBio whether the drop is intended; [rigid_bodies.md](rigid_bodies.md), section 15.

## 9d. `laugon` on the contact potential (Handoff AG, piece 4f, December 6, 2026)

`laugon` is a hidden integer parameter of `FEContactPotential` (4.13.0 and develop `a2a2bda`). The interface has no `Augment` and no equations of its own, so a number leaves it a penalty form: with 1 FEBio runs one augmentation pass per time step, in which the potential reports itself converged, and the run is the penalty run (`cp_patch_laugon`, `bk_contact_potential_patch` with `laugon` 1: FEBio develop's 56 iterations, the same as without it; `tests/test_clip_adjacent.py`). Read the same way here, with a note in the coverage report. A word is an input error in FEBio ("invalid value"), and another word than `PENALTY` is refused here with that message; `PENALTY`, which the published mitral input has, is read as 0 (row 5b of [deviations.md](deviations.md)). Replaces the refusal of `AUGLAG` that stood until then.

## 10. Reserved

- Tied contact. `sticky`, which the dilation model uses, is built since November 29 in its penalty form ([contact.md](contact.md#sticky-contact-penalty-form)), and the coverage report reads the dilation model ([valve_workflow.md](valve_workflow.md), section 7); no run of it is held by a test.
- Sliding contact with friction for devices.
- Cutting the step on a facet crossing (`check_intersections`); the count of crossings is built.
- The pair search captured in a CUDA graph. The contact note records that `hessian_bsr` has not been exercised under capture.

## 11. Depends on

The residual sign and the `Term` contract of the run path. The two questions the contact note poses to Steve (pair multiplicity in self-contact, and how `kc` is specified across pair classes) stay with that note and are not repeated here.
