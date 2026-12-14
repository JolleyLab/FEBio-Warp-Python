# Shape enforcement: sliding-elastic with tension, the slide line, and fixed rigid targets

First template for discussion, November 28, 2026 (v0.2). Nothing here is settled. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Scope.** The FEBio features with which FEBio FINESSE (Laurence, Sabin, Sulentic, Daemer, Maas, Weiss, Jolley, Ann Biomed Eng 2025, doi 10.1007/s10439-024-03637-3) draws a simulated valve onto an image-derived shape: a `sliding-elastic` interface with the tension flag against a fixed rigid surface, the `slide-line` constraint between two edges (FEBio 4.10), a rigid body fixed in all six components, a prescribed displacement with one value per node from a `NodeData` map, and the outputs the method reads. Each is a generic FEBio feature. The open inputs are those of FEBio model repository project 137.

**The rule followed.** FEBio decides the inputs, the formulations and the outputs. The internals are arranged for Warp: kernels on the device, parameters as device arrays that carry gradients, and tangents that are the exact derivative of the force. Where that differs from FEBio it is listed in section 6.

## 1. Summary

- **The three public FINESSE inputs run end to end and agree with FEBio.** `FINESSE_HLHS.feb`, `FINESSE_Mitral.feb` and `FINESSE_CAVC.feb` of project 137, with a capped time step (section 5): final leaflet node positions within 0.009 to 0.019 mm of FEBio's at the 95th percentile, on displacements up to 19 mm; the median first principal strain agrees to 2e-4. On one GPU the runs take 159 to 769 s against 573 to 3,310 s for FEBio 4.13.0 with Pardiso on 8 threads.
- **Each feature agrees with FEBio on a small generated case**, on CPU and on a GPU, to between 1e-12 and 1e-10 (section 7).
- **One tangent is not FEBio's, and one was not.** The slide line has an exact symmetric tangent, of which the stiffness of FEBio 4.13.0 is a special case; with it the same solution takes 47 iterations where the form of 4.13.0 takes 105. FEBio has the linearization of the force since its commit `e71ed38` (December 1, 2026) and then takes the same 47 ([section 7](#febio-with-the-corrected-slide-line-stiffness)). The sliding-elastic tangent is the exact derivative of FEBio's force and is not symmetric; FEBio's slip-branch stiffness is not transcribed.
- **A fixed rigid body is geometry.** It needs no unknowns, no mass and no rigid solver. Since November 29 a rigid body whose motion the input sets completely is read the same way, with its nodes prescribed ([constraints.md](constraints.md)); a rigid body with a component left open is refused.
- **Gradients pass through all of it.** With respect to each enforcement penalty and the leaflet material, through a static solve and through the steps of a dynamic run, against central differences.
- **Two cautions.** The enforcement force has small jumps when an integration point changes target facet, in FEBio as here (section 8). At FEBio's usual tolerance (`dtol` 1e-3) this is not seen; at a tight tolerance a valve-size run may not converge. And on the largest input (CAVC) 14 to 16 of about 1,000 steps do not converge late in the penalty ramp and are repeated with a smaller step; FEBio gets through the same stretch by reforming its stiffness within the step (decision F7).

## 2. From the input to terms

```mermaid
flowchart TB
    subgraph input["FEBio input"]
        nd["NodeData maps<br/>prescribed displacement,<br/>value type math or map"]
        rb["rigid body material,<br/>rigid_fixed"]
        se["contact, type<br/>sliding-elastic<br/>tension 1, penalty<br/>on a load curve"]
        sl["Constraints, type<br/>slide-line<br/>primary and<br/>secondary Edge"]
    end
    nd --> ft["Field table<br/>one prescribed value<br/>per entry"]
    rb --> geo["Fixed rigid part<br/>nodes fixed, a term that<br/>adds nothing, a wp.Mesh<br/>of its surface"]
    geo --> seT["SlidingElastic term<br/>blocks in the fixed pattern"]
    se --> seT
    sl --> slT["SlideLine term<br/>blocks in a matrix<br/>of its own"]
    seT --> newton["Newton step with the other terms"]
    slT --> newton
    ft --> newton
    newton --> out["Outputs per state<br/>Lagrange strain, principal strains,<br/>contact gap and pressure"]
    newton -.-> adj["Adjoint<br/>projection and segment<br/>held fixed"]
```

## 3. What FEBio does

Read from the source at `e4df3f8` (4.13.0).

| Feature | FEBio | Source |
| --- | --- | --- |
| `sliding-elastic`, the case FINESSE uses | At each integration point of a primary facet (2x2 Gauss on a quad4), the ray along the current facet normal `nu` meets the secondary surface at `q`. Gap `g = nu . (r - q)`; traction `-(Lm + eps g) nu`; nodal forces with the current area. With `tension` 1 a point stays active whatever the sign. The facet found last time is kept while the ray still meets it | `FESlidingElasticInterface.cpp`, `FENormalProjection.cpp`, `FESurface.cpp` (`IntersectTri`, `IntersectQuad`) |
| `slide-line` | Each node of the primary edge is projected to its closest point on the secondary edge (every segment tried, clamped to the segment). Force `w (Lm + eps g)` along the unit vector to that point, with `w` half the reference length of each adjoining primary segment; the opposite force goes to the two nodes of the segment | `FESlideLineConstraint.cpp` |
| Rigid body, `rigid_fixed` | The nodes of a part of `rigid body` material follow six unknowns of the body; `rigid_fixed` fixes the chosen ones | `FERigidMaterial.cpp`, `FERigidBC.cpp` |
| Prescribed value from a map | `value type="math"` or `"map"` naming a scalar `NodeData`; the value of node i is row i of the map times the load curve | `FEPrescribedDOF.cpp`, `FEScalarValuator.cpp` |
| Nodes that no element uses | Excluded from the analysis | `FEMesh::RemoveIsolatedVertices` |
| `SMOOTH STEP` load curve | A quintic step between two points | `PointCurve.cpp` |
| Strain outputs | `Lagrange strain` and the log variables Ex..Exz: mean over the integration points; E1..E3: mean of each principal value, by a closed form | `FEBioMechPlot.cpp`, `FEBioMechData.cpp`, `mat3d.cpp` |

### The augmented Lagrangian of the two terms (handoff AM, part AM1)

Read December 7, 2026 from the source at `e4df3f8`. `FESlidingElasticInterface.cpp`, `FEContactSurface.cpp` and `FENewtonSolver.cpp` are the same at develop `101d2b0`; `FESlideLineConstraint.cpp` differs there in its stiffness only, not in `Augment`. The FEBio runs below are of the pinned commit built with MKL 2024.2 Pardiso, one thread, on the GPU workstation; that build reproduces the stored MKL references `sd_blocks_tension`, `sd_blocks_two_pass`, `te_blocks` and `tv_small_deploy_short` exactly (every logged number and every iteration count).

**`sliding-elastic`** (`Augment`, `ContactTraction`, `ProjectSurface`, `ReleaseContactPoint`; `FEContactSurface::GetGPSurfaceTraction`)

| Point | FEBio |
| --- | --- |
| Multiplier | `m_Lmd`, a scalar per integration point, 0 at the start; `m_Lmt` (the vector form) matters only with friction. Both are serialized, so a failed time step restores them |
| Force | Normal traction `Ln = Lmd + eps g`, `eps` = `penalty` times the point's auto-penalty factor times the penalty scale factor. With `tension` 1 there is no bracket and no release on the sign of `Ln` |
| Skip | `tolerance` <= 0 and `gaptol` <= 0: the pass returns converged at once and logs "Augmentation skipped since tolerance is zero." |
| Update, `smooth_aug` 0 | `Lmd <- Lmd + eps g` at every active point, on every pass, the pass that then reports converged included |
| Update, `smooth_aug` 1 | `Lmd <- -(t . nu)` with `t` from the stress of the solid element under the facet, projected to its nodes and back. For a facet whose element is not a solid (a shell) the tractions are zero, so every multiplier is set to 0 at every pass |
| Secondary surface | The same update runs over the secondary surface's points. For a fixed rigid target with one pass their gap is 0 and their multipliers stay 0 |
| Norms | `normL0`, `normL1`: sums of squares of the multipliers before and after the update, with no square root; `lnorm = abs((normL1 - normL0) / normL1)`, or the absolute difference when `normL1` is 0. `maxgap`: the largest `abs(g)` over the active points |
| Convergence | Not converged if `gaptol` > 0 and `maxgap` > `gaptol`, or if `tolerance` > 0 and `lnorm` > `tolerance`, or while `naug` < `minaug`; converged once `naug` >= `maxaug` (so a time step makes at most `maxaug` + 1 passes) |
| After the pass | `ProjectSurface(..., true)` (segment update forced), then stick or slip is frozen until the next first iteration |
| Release | FEBio's gap is positive into the target. A point with `g` > `search_radius` is released and its multiplier set to 0, with `tension` 1 too; on the open side the limit is the search radius of the closest-point projection, which finds no facet, so the point gives no traction and is released (`search_radius` 1.0 by default) |
| Log | `sliding interface # n`, then `D multiplier` and `maximum gap`, current against required (`***` when the tolerance is 0) |
| Outputs | `contact pressure` is `Ln`, the multiplier included. `contact force` is one vector per surface, the net force summed in `LoadVector` (`m_Ft`), not a nodal field. Built December 8 (part AM4), with `contact traction` and `Term.nodal_force`: [output.md](output.md), section 3.10 |

**`slide-line`** (`FESlideLineConstraint::Augment`, `ProjectPoints`)

| Point | FEBio |
| --- | --- |
| Multiplier | `Lm`, a scalar per node of the primary line, 0 at the start, set to 0 (with the gap) when the node loses its projection. Serialized |
| Force | `tn = Lm + eps gap` along the unit vector to the closest point; the gap is the distance, never negative. At develop the stiffness takes the penalty limit at exactly zero gap, where the direction of a multiplier is not defined |
| Norms | `lnorm` from the square roots of the sums of squares, the "after" value being the trial `Lm + eps gap`. `gnorm` is the change of the root mean square gap since the last pass, the mean taken over nodes with a gap above 0 (`m_normg0` is 0 at the first pass of a time step) |
| Convergence | As for sliding-elastic with `tolerance`, `gaptol` (on `gnorm`), `minaug`, `maxaug` |
| Update | `Lm <- Lm + eps gap`, only on a pass that has not converged |
| Log | `slide line # n`, then `normal force` and `gap function` |
| No | Tension flag, smoothed form, skip on zero tolerances |
| Default of `tolerance` | None: the constructor does not initialize `m_atol` (it sets `m_naugmin`, `m_naugmax`, `m_gtol` and `m_nsegup`), so an input without it reads an undefined value. Here an augmented slide-line without `tolerance` is refused |

**The solver** (`FESolver::Augment`, `FENewtonSolver::DoAugmentations`): every active interface, nonlinear constraint and domain is asked, without short-circuit; the reformation count is reset; if one has not converged the model is updated, the residual computed anew, and the stiffness reformed only with `max_ups` 0 or `reform_augment`.

**FEBio runs** on variants of `se_patch_to_target` (the input as stored: penalty 30 on a ramp, `tolerance` 0.1, `gaptol` 0, `maxaug` 10, `smooth_aug` 1):

| Variant | Iterations | Augmentations per time step | Leaflet `abs(gap)` at the end, per facet: median, largest (mm) | Pressure, median |
| --- | --- | --- | --- | --- |
| As stored (penalty) | 67 | none | 0.296, 0.671 | -8.87 |
| `laugon` 1, `smooth_aug` 1 | 67 | 1 in each, `D multiplier` 0 | 0.296, 0.671 (displacement identical to the penalty run, to the last digit) | -8.87 |
| `laugon` 1, `smooth_aug` 0 | 412 | 11, 11, 8, 5, 4, 4, 3, 2, 3, 2 (the first two time steps end at `maxaug`) | 0.185, 0.590 | -126.8 |
| Two steps: the penalty interface declared in step 1, an augmented one (`smooth_aug` 0) on the same surfaces declared in step 2 (two time steps of 0.5) | 67 + 162 | none, then 11 and 9 | see below | |
| As above, with the penalty interface in the model section instead | 67 + 167 | none, then 11 and 9 | | |

- **`smooth_aug` 1 on shells is the penalty run.** Confirmed: each pass reports `D multiplier` 0 and converges; the results equal those of the penalty input.
- **An interface declared in step 2 is accepted.** The interface declared in step 1 stops acting at the end of its step: at the first converged state of step 2 the augmented interface, with multiplier 0 and the same penalty, reports the `maximum gap` with which step 1 ended (0.7703) and its first pass reports `D multiplier` 1 (from multipliers that were all 0). So step 2 starts from the penalty state with zero multipliers. Declared in the model section instead, the penalty interface stays on in step 2 beside the augmented one (the penalty is doubled; first `maximum gap` 0.7718). The end state of step 2 of the first form is within 0.006 mm of the single-step augmented run.
- **FEBio's log reads the first interface on the surface.** In the step-local form the `face_data` record on `leaflet` writes the gap and pressure of the step-1 interface, frozen at its last values, through step 2. A comparison of step 2 must use the augmentation reports and the displacements, or a plot file.
- **`maximum gap` on this case does not fall.** It is held by integration points next to the pinned edges, which cannot reach the target (0.77 to 0.83 mm throughout), while the median falls from 0.30 to 0.19 mm. A case for `gaptol` needs a target the whole patch can reach.

## 4. What is built

| Piece | File | Notes |
| --- | --- | --- |
| Per-node prescribed values | `constraints/prescribed.py`, `discretization/fields.py` | A number, or the name of a scalar map on the same nodes in the same order. General math expressions are refused |
| Edges as segments | `model/model.py` (`Mesh.edge`) | line2 only |
| Fixed rigid parts | `constraints/rigid_parts.py`, `constraints/rigid.py` | Nodes kept and fixed, not dropped. `RigidGeometryPart` (`FixedRigidPart` is its earlier name, kept) holds the part's place in the term list and adds no force, stiffness or mass |
| `slide-line` | `constraints/slide_line.py` | Penalty; exact tangent, which is FEBio's since its commit `e71ed38`, or the stiffness of FEBio 4.13.0 (`SlideLine.tangent`, set by the choice `slide_line_tangent` of `build_system`: `"exact"` by default, `"febio-4.13"` for that of 4.13.0; [deviations.md](deviations.md), table of defaults); penalty as a value times its load curve. Since December 8, 2026 also `laugon` AUGLAG or 1 (`SlideLineAugmented`, handoff AM, part AM3): `augment` as FEBio's (section 3), the update only on a pass that has not converged, the multipliers kept, restored and in the restart record; refused without `tolerance`, which FEBio's constructor leaves unset |
| `sliding-elastic` | `contact/sliding_elastic.py` | Penalty, one pass, no friction, `tension` 1, quad4 primary, tri3 or quad4 secondary on a fixed rigid body. Candidate facets from a `wp.Mesh` hierarchy of the target, each tested in double precision. Since December 7, 2026 also `laugon` AUGLAG or 1 (`SlidingElasticAugmented`, handoff AM, part AM2): a multiplier per integration point, `augment` as FEBio's (section 3), the release beyond `search_radius`, the multipliers kept, restored on a failed time step and in the restart record; `smooth_aug` 1 on shells read as FEBio runs it (every multiplier zero), refused on a primary of solids. The interface may be declared in a later step. The adjoint refuses the augmented term by name (section 8) |
| Outputs | `elements/brick_domain.py`, `analysis/steps.py`, `results.py`, `io/xplt.py` | Strain as a kernel on the State; gap and pressure per facet |

## 5. Initial explorations

| Explored | Result |
| --- | --- |
| Each feature against FEBio on a small case | Section 7 |
| The public HLHS input as published, against FEBio 4.13.0 with Pardiso on 8 threads | Positions within 0.015 mm at the 95th percentile; 35 s on one GPU with cuDSS against 81 s |
| The public mitral input as published | FEBio 4.13.0 ends with an error at 87 percent of the simulated time, which is why the next row caps the time step |
| The three public inputs with a capped time step (`dtmax` a tenth of the step size, 10 retries, the step halved on a failure; 1,000 steps), one Quadro RTX 8000 with `"cudss-reuse"` ([linear_solve.md](linear_solve.md), section 6) | HLHS: 194 s with FEBio's contact form and 159 s with the smooth form, against 573 s; no failed step; positions within 0.009 and 0.010 mm at the 95th percentile. Mitral: 769 s and 628 s against 2,862 s; no failed step; 0.010 and 0.015 mm. CAVC: 693 s and 631 s against 3,310 s; 16 and 14 failed steps, each repeated with a smaller step; 0.018 and 0.019 mm. No facet of the leaflets crosses another in any state checked ([contact_in_run.md](contact_in_run.md)) |
| Slide line at twice the penalty of the reference case | FEBio's iteration does not converge at the last step; with the exact tangent the run completes |
| Gradients | With respect to the penalties and the material: against central differences to 1e-6 or better through a static solve and through six dynamic steps. A pressure and a penalty recovered from an observed shape in 15 evaluations (`examples/finesse/recover_pressure_and_penalty.py`). Through the whole HLHS run as published (110 dynamic steps): section 8 |
| The target search | Same facets as trying every facet, point by point; 83 ms to 3 ms per update on 12,960 points against 4,820 facets |

## 6. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| F1 | Slide-line tangent. FEBio's stiffness `eps w c c^T (I - t t^T)` is the derivative only inside a segment of a fixed line with no multiplier | (a) FEBio's. (b) The exact Hessian of the constraint energy | (b) by default, (a) as a setting; and whether FEBio would take the exact form. Built so (`slide_line_tangent`). **Settled, December 2, 2026:** FEBio has the linearization of the force since its commit `e71ed38` (Steve Maas, issue 70), so (b) is FEBio's value; (a) stays as `"febio-4.13"` ([below](#febio-with-the-corrected-slide-line-stiffness)) | Steve |
| F2 | Sliding-elastic tangent | (a) Transcribe FEBio's slip-branch stiffness. (b) The exact derivative of FEBio's force with the facet held | (b). Converged results agree; iteration counts do not (45 against 55 on the reference case). With the augmented Lagrangian (December 7, 2026) the gap in iterations is larger: 197 against FEBio's 412 on `se_al_patch_to_target`, 45 against 67 on `se_al_smooth_shells`; the augmentation reports agree pass by pass (section 7). Built as (b), with no setting for (a); still open | Steve, Jeff |
| F3 | The search window. FEBio takes candidates from an octree within the search radius | A facet counts if its ray parameter lies within the search radius on both sides | To confirm against FEBio's intent; it is this draft's reading | Steve |
| F4 | A fixed rigid body | (a) Geometry only. (b) Wait for rigid bodies (decision B1 of [constraints.md](constraints.md)) | (a) now; (b) is not needed by any FINESSE input. Built as (a); still open | Steve |
| F5 | Jumps at a change of facet (section 8) | (a) As FEBio. (b) A smoothed projection for optimization, as the smooth contact tier does for the potential | (a) for results compared with FEBio; (b) to explore before gradients on valve-size runs are relied on | Jeff, Warp team |
| F6 | Prescribed values and penalties as design variables | Device arrays that carry gradients (decision B2) | Done for the penalties; the nodal map is still a host array | Warp team |
| F7 | Steps that do not converge late in the penalty ramp on the largest public input (14 to 16 of about 1,000 on CAVC, with either contact form) | (a) As now: the step is repeated with a smaller one. (b) Find the cause first; the likely one is the target facet of a point switching between iterates, which the exact tangent does not see. (c) A smoothed projection, as in F5 | (b), then (c) if that is the cause. Not yet investigated | Steve, Jeff |

## 7. Verification

FEBio 4.13.0 at `e4df3f8`. References in `references/small_problems`, all generated geometry. The `se_al_` references come from the build with MKL 2024.2 Pardiso (section 3), with FEBio's augmentation reports in `febio/se_al_reports.json`; measured on CPU and an RTX 6000 Ada (`tests/test_sliding_elastic_auglag.py`). Dynamic runs: [below](#in-a-dynamic-run-december-8-2026).

| Case | What it exercises | Agreement with FEBio |
| --- | --- | --- |
| `sh_annulus_map` | Boundary nodes following per-node maps | Displacement 6e-13, stress 1.5e-12, FEBio's iteration counts |
| `sl_fixed_curve`, `sl_moving_curve` | Slide line to a fixed and to a deformable line | With the stiffness of FEBio 4.13.0 (`"febio-4.13"`): 4e-12 and FEBio's iteration counts (105, 111). With the exact tangent: 1.5e-9, 47 iterations |
| `sl_al_fixed_curve`, `sl_al_moving_curve` | The slide line by augmented Lagrangian, `tolerance` 0.01, against FEBio at `e71ed38` with MKL Pardiso (`febio_dev/`) | Every one of FEBio's 96 and 75 reports (`normal force`, `gap function`) within 4.6e-7; displacement and stress within 4.1e-12; 330 and 284 iterations against FEBio's 331 and 285, one time step of each differing by one where the residual is at round-off beside `min_residual`, as on `sl_smooth_step`; on a GPU the totals move one either side between runs (329 to 331, 283 to 285, in 84 runs of each), since 35 of 96 and 19 of 75 Newton passes end only through `min_residual`, at round-off, so the test allows two. The smallest gap reached is 9.2e-3 and 7.2e-3 mm, where the direction of the force is well defined; neither case approaches zero gap. Suite `co61` (augmented, a rigid body) was not run: the suite is not on the workstation |
| `sl_smooth_step` | A penalty on a `SMOOTH STEP` curve | 1e-10 at every step, FEBio's iteration counts |
| `se_patch_to_target`, `_flipped` | Shape enforcement on a tri3 target, either orientation | Displacement 8e-11, stress 4e-10, gap 7e-13; strain components 1.2e-11, principal strains 8e-10 |
| `se_patch_to_quad_target` | The same on bilinear quad4 facets | Displacement 1e-10 |
| `se_al_patch_to_target`, `se_al_patch_to_quad_target` | The augmented Lagrangian, `smooth_aug` 0, `tolerance` 0.1; the first two time steps end at `maxaug` | Every one of FEBio's 53 augmentation reports, in order: `D multiplier` within 2.9e-6 and 4.3e-7 of FEBio's (relative), `maximum gap` within 7e-8. Logged values within 3e-7 (tri3) and 2.9e-6 (quad4) of the largest of each record. Iterations 197 and 201 against FEBio's 412 and 414 (decision F2). Pressure and gap are those of the last residual of a time step, before its last augmentation, as FEBio's `m_Ln` |
| `se_al_smooth_shells` | `smooth_aug` 1 on shells | FEBio's 10 reports (`D multiplier` 0); displacement equal to the penalty run of `se_patch_to_target` to the last digit, as in FEBio |
| `se_al_dome_gaptol` | `tolerance` 0, `gaptol` 0.02 on a dome target that meets the pinned edges, so the whole patch can reach it: six passes in the first time step, one in each after | FEBio's 15 reports within 3.6e-7; logged values within 6.3e-9 |
| `se_al_two_steps` | The penalty interface in step 1, an augmented one declared in step 2 (section 3) | FEBio's 20 reports within 3.8e-7; displacement and stress within 2.5e-9 in both steps. FEBio's `face_data` of step 2 holds the step-1 interface's last values (section 3); this code writes zeros for that surface in step 2, as for any interface that does not act. Compared in step 1 only. Not changed here |
| `se_plot_patch_to_target`, `se_al_plot_patch_to_target` | `se_patch_to_target` and `se_al_patch_to_target` with `contact force`, `contact pressure`, `contact traction` and `contact gap` in the plot file, which is kept with the reference (part AM4) | At every state: the penalty form to single precision, the augmented within 3e-7 of the largest value; FEBio's `contact force` on the target is minus that on the patch, and zero at time zero. `Term.nodal_force` summed over the patch equals `contact force` to 1e-12; after the last augmentation it is the force with the multipliers from before it ([output.md](output.md), section 3.10; `tests/test_sliding_elastic_outputs.py`) |
| `FINESSE_HLHS.feb`, project 137 | A published patient input, end to end | Section 1. Not stored in the repository: patient-derived |

The suite has no problem with `slide-line`, with the tension flag, or with a prescribed value from a nodal map.

### In a dynamic run (December 8, 2026)

The FINESSE inputs are dynamic, so the augmented Lagrangian was checked in dynamic runs with FINESSE's solver settings (`dtol` 1e-7, `etol` 1e-12, a fixed time step of 5e-5, no auto-stepper) on Lee-Sacks shells pulled to a tri3 target with `tension` 1, `tolerance` 0.1 and `smooth_aug` 0. The inputs are written by `generate_sliding_auglag_dynamic.py`, with references from the build with MKL Pardiso at `e4df3f8` and FEBio's reports in `febio/se_al_dyn_reports.json`. They were measured on CPU and on a Quadro RTX 8000 with the same numbers (`tests/test_sliding_elastic_auglag.py`, `DynamicAgainstFEBio`).

| Case | What it exercises | Agreement with FEBio |
| --- | --- | --- |
| `se_dyn_cantilever` | The penalty form: two shells pinned at one edge and pulled to the target, 100 steps | Logged values within 1.4e-9 (displacement), 3.3e-9 (contact), 2.7e-8 (strain) |
| `se_al_dyn_cantilever` | The same with `laugon` 1, 40 steps; augmentation in every time step | Each of FEBio's 121 reports: `D multiplier` within 4.6e-7, `maximum gap` within 2.9e-7. Logged values within 2.6e-8 |
| `se_al_dyn_late` | A penalty of zero for half the run and then ramped, a wide target | Each of FEBio's 132 reports within 4.4e-7. Logged values within 1.2e-8 |
| `se_al_dyn_patch_maxaug2` | A 6 by 6 patch pinned on its edges to a bump target, `maxaug` 2, so time steps end at `maxaug` | Each of FEBio's 39 reports within 4.4e-7. Logged values within 2.6e-8 |
| `se_al_dyn_cantilever_long` | `se_al_dyn_cantilever` run to 0.005 | FEBio stops with a negative Jacobian at its attempt at 0.0024. This code fails at the same time step, after the same 158 reports, each within 4.6e-7. No reference is stored, since `make_references.py` writes none for a failed run. The time and the reports are in the reports file |

Two things that first made the codes differ, and the cases built to avoid them:

- **A target that ends close to the shells' edge.** When the target overhangs the shells by less than a step's motion, the facets each code finds near the edge differ (decision F3). The cases use a target that overhangs by the shell size.
- **An iterate with a negative Jacobian in FEBio.** FEBio's iteration can pass through an iterate with a negative Jacobian and recover. With the exact tangent here the iterates differ (decision F2), so FEBio's then cut time step is not reproduced. The cases are gentle enough that FEBio has no such iterate.

**With the auto-stepper.** The runs can't be compared report by report. The step sizes follow the iteration counts, which differ (decision F2).

**Augmentation in every time step of a dynamic run can be unstable.** This happens in FEBio as well as here, at the same time (`se_al_dyn_cantilever_long`).

**On the FINESSE valves (handoff AM, part AM5; not stored: patient-derived).** These are findings only. FINESSE needs manual adjustment of each input, so the valves are not a benchmark of the method.

- With `laugon` 1 and `smooth_aug` 1, the run is the penalty run, as on `se_al_smooth_shells`.
- With `laugon` 1 and `smooth_aug` 0, the runs diverge after the penalty switches on, in FEBio as here.
- With `gaptol`, a run can't proceed: the gap tolerance can't be met while the penalty curve is zero.

The penalty form runs all three valves (section 5) and stays the form for FINESSE. The augmented Lagrangian stays as FEBio's feature, verified on the cases above.

### FEBio with the corrected slide-line stiffness

FEBio's commit `e71ed38` (develop, December 1, 2026) replaces `ContactNodalStiffness` of the slide-line with the linearization of its force: the penalty part, the geometric part for a traction that is not zero, and the change of the closest point inside a segment. On December 2, 2026 FEBio was built at that commit beside the pinned build (same options: GCC 11.5, no MKL, skyline solver, one thread) and run on the slide-line cases. Iterations over the ten steps. The stored references stay those of 4.13.0.

| Case | FEBio 4.13.0 (`e4df3f8`) | Here, `"febio-4.13"` | FEBio at `e71ed38` | Here, `"exact"` (the default) | Displacement, here with `"exact"` against FEBio at `e71ed38` |
| --- | --- | --- | --- | --- | --- |
| `sl_fixed_curve` | 105 | 105 | 47 | 47 | 4.1e-12 |
| `sl_moving_curve` | 111 | 111 | 47 | 47 | 3.8e-12 |
| `sl_smooth_step` | 105 | 105 | 47 | 48 | 4.1e-12 |
| `sl_fixed_curve` with a penalty of 8 | fails at time 1 | fails at time 1 | 45 | 45 | 3.8e-12 |
| Suite `co61` (augmented Lagrangian, a rigid body; not run here) | 71 | | 59 | | |

On the first, second and fourth case FEBio at `e71ed38` takes the iterations of the exact tangent here in every step. On `sl_smooth_step` one step differs by one: the convergence norms of the iterates agree to six digits, and the third iterate's residual norm is at round-off beside `min_residual` (7.8e-21 there, 1.1e-20 here, against 1e-20), which ends FEBio's step. FEBio's own displacements move by 4e-10 to 1.4e-9 between the two versions, inside the inputs' `dtol` of 1e-7.

## 8. Gradients, and where they are limited

| Point | Statement |
| --- | --- |
| What is held fixed | The target facet of each integration point and the segment of each slide-line node, at the converged state. As the contact pairs (decision S3 of [sensitivity.md](sensitivity.md)) |
| Parameters | Each interface's and each constraint's penalty; with them every other parameter of the system |
| Strain as an objective | `BrickDomain.lagrange_strain(state)` on a tape |
| The jump at a change of facet | A point keeps its facet while the ray meets it within `search_tol`, on the plane of that facet extended, and then takes another. The gap changes by a small step there. With a tri3 target the normal also jumps between facets. FEBio does the same. On the public HLHS input the forward run converges at `dtol` 1e-3 and stops converging partway at 1e-7. This limits how tightly a gradient on such a run can be checked, and is the reason for decision F5 |
| Through a whole valve run | The HLHS input as published, FEBio's contact form, the input's own tolerances; output: the mean first principal Lagrange strain at the end. Forward run 35 s; one reverse sweep 22 s for the derivative with respect to all 159 parameters (4 material, 151 nodal forces, the pressure, 3 penalties). Against central differences of whole runs: the pressure to 0.4 percent, the nodal forces together to 1.1 percent. For a penalty the output carries jitter of about 1e-4 from changes of facet, as large as its whole change for steps up to 5 percent, so a difference quotient is only steady at steps of 10 to 20 percent; there the adjoint is about 10 percent lower. So the sweep gives the trend with respect to a penalty and is not confirmed more tightly than that |
| The augmented Lagrangian | Refused by the adjoint by name (`adjoint_ready` False on `SlidingElasticAugmented`) until the design of gradients with multipliers (handoff AM, part AM6) is reviewed: what is wanted differs between an objective that does not read the enforcement force and one that is the force |
| Not yet | The nodal map as a design variable; gradients with respect to the target geometry; a gradient through the capped runs |

## 9. Reserved

- Friction, shell bottoms; `smooth_aug` 1 on a primary of solid elements. Two passes, `auto_penalty`, an offset and `tension` 0 are built since December 2, 2026 for a secondary surface that can move, in a term of its own with FEBio's stiffness (`contact/sliding_pair.py`; [contact.md](contact.md#sliding-elastic-between-two-deformable-bodies)); the term of this note keeps the fixed rigid target, with its exact tangent, unchanged.
- tri3 primary facets.
- Three-node edges; `seg_up`.
- Rigid bodies that move, rigid loads and joints.
- General math expressions for prescribed values.

## 10. Depends on

The `Term` contract of the run path; the contact potential in a run for leaflet self-contact ([contact_in_run.md](contact_in_run.md)); the reverse sweep over steps ([sensitivity.md](sensitivity.md)); a non-symmetric linear solve, and for the larger inputs the cuDSS methods with a grow-only pattern ([linear_solve.md](linear_solve.md)).
