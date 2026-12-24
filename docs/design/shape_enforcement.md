# Shape enforcement: sliding-elastic with tension, the slide line, and fixed rigid targets

FEBio FINESSE (Laurence, Sabin, Sulentic, Daemer, Maas, Weiss, Jolley, Ann Biomed Eng 2025, doi
10.1007/s10439-024-03637-3) draws a simulated valve onto an image-derived shape with generic FEBio
features: `sliding-elastic` with `tension` 1 against a fixed rigid surface, the `slide-line`
constraint, a rigid body fixed in all six components, a prescribed displacement per node from a
`NodeData` map, and strain and contact outputs. Its public inputs are those of FEBio model
repository project 137. This note leans on [contact.md](contact.md) for `sliding-elastic` between
surfaces that both move, [rigid_bodies.md](rigid_bodies.md) for bodies with unknowns, and
[sensitivity.md](sensitivity.md) for the reverse sweep. The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **The three public FINESSE inputs run end to end and agree with FEBio** with a capped time step
  (section 5). They are not stored in the repository.
- **Each piece agrees with FEBio on a small generated case**, on CPU and on a GPU (section 7).
- **Two tangents differ from FEBio 4.13.0.** The slide line has the exact, symmetric tangent of its
  energy, FEBio's own since develop `e71ed38` (F1). The sliding-elastic tangent is the exact
  derivative of FEBio's force with the facet held, not symmetric (F2). Converged results agree;
  iteration counts do not.
- **Penalty and augmented Lagrangian** (`laugon` PENALTY or AUGLAG) for both terms, the latter as
  FEBio's `Augment`. The augmented form is checked on small cases only; the penalty form runs the
  valves ([finding](../../findings/2026-12-08_finesse-valves-augmented-lagrangian.md)).
- **Gradients** pass through the penalty forms, static and dynamic; the adjoint refuses the
  augmented forms (section 8).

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
    rb --> geo["Fixed rigid part<br/>nodes fixed, a term that<br/>adds nothing, the octree<br/>of its surface"]
    geo --> seT["SlidingElastic term<br/>blocks in the fixed pattern"]
    se --> seT
    sl --> slT["SlideLine term<br/>blocks in a matrix<br/>of its own"]
    seT --> newton["Newton step with the other terms;<br/>augmentation after convergence"]
    slT --> newton
    ft --> newton
    newton --> out["Outputs per state<br/>Lagrange strain, principal strains,<br/>contact gap, pressure, traction, force"]
    newton -.-> adj["Adjoint (penalty forms)<br/>facet and segment held fixed"]
```

## 3. What FEBio does

Read from the source at `e4df3f8` (4.13.0).

| Feature | FEBio | Source |
| --- | --- | --- |
| `sliding-elastic`, the case FINESSE uses | At each integration point of a primary facet (2x2 Gauss on a quad4), the ray along the current normal `nu` meets the secondary surface at `q`. Gap `g = nu . (r - q)`; traction `-(Lm + eps g) nu`; nodal forces with the current area. With `tension` 1 a point stays active whatever the sign. The facet found last time is kept while the ray still meets it | `FESlidingElasticInterface.cpp`, `FENormalProjection.cpp`, `FESurface.cpp` (`IntersectTri`, `IntersectQuad`) |
| `slide-line` | Each primary node is projected to its closest point on the secondary edge (every segment tried, clamped). Force `w (Lm + eps g)` toward that point, `w` half the reference length of each adjoining primary segment; the opposite force goes to the segment's two nodes | `FESlideLineConstraint.cpp` |
| Rigid body, `rigid_fixed` | The nodes of a `rigid body` part follow six unknowns of the body; `rigid_fixed` fixes the chosen ones | `FERigidMaterial.cpp`; `FERigidFixedBCNew` in `RigidBC.cpp` |
| Prescribed value from a map | `value type="math"` or `"map"` naming a scalar `NodeData`; node i takes row i of the map times the load curve, with no check that map and condition list the same nodes | `FEPrescribedDOF.cpp`, `FEScalarValuator.cpp` |
| Nodes that no element uses | Left out of the analysis | `FEMesh::RemoveIsolatedVertices` |
| `SMOOTH STEP` load curve | A quintic step between two points | `PointCurve.cpp` |
| Strain outputs | `Lagrange strain` and log variables Ex..Exz: mean over the integration points; E1..E3: mean of each principal value, by a closed form | `FEBioMechPlot.cpp`, `FEBioMechData.cpp`, `mat3d.cpp` |

### The augmented Lagrangian of the two terms

Read at `e4df3f8`; `FESlidingElasticInterface.cpp`, `FEContactSurface.cpp` and `FENewtonSolver.cpp`
are the same at develop `101d2b0`, and `FESlideLineConstraint.cpp` differs there in its stiffness
only.

**`sliding-elastic`** (`Augment`, `ProjectSurface`, `FEContactSurface::GetGPSurfaceTraction`):

| Point | FEBio |
| --- | --- |
| Multiplier | `m_Lmd` per integration point, 0 at the start, serialized so a failed time step restores it |
| Skip | `tolerance` <= 0 and `gaptol` <= 0: the pass returns converged at once |
| `smooth_aug` 0 | `Lmd <- Lmd + eps g` at every active point on every pass, the one reporting convergence included |
| `smooth_aug` 1 | `Lmd <- -(t . nu)` from the stress of the solid under the facet; with no solid there (a shell) the traction is zero, so every multiplier is 0 and the run is the penalty run |
| Convergence | `lnorm` from sums of squares of the multipliers, no square root; `maxgap` the largest `abs(g)`. Not converged if `gaptol` > 0 and `maxgap` > `gaptol`, or `tolerance` > 0 and `lnorm` > `tolerance`, or `naug` < `minaug`; converged once `naug` >= `maxaug` |
| Release (`ProjectSurface`, both forms) | The gap is positive into the target. A point with `g` > `search_radius` or no projection is released and its multiplier zeroed, with `tension` 1 too. On the open side there is no limit: a facet in an octree box near the point is taken at any distance (F3) |
| Outputs | `contact pressure` includes the multiplier; `contact force` is one vector per surface (`m_Ft`). Both are set in the update and `LoadVector`, so after the last pass of a time step they hold the multipliers from before it |

**`slide-line`** (`Augment`, `ProjectPoints`): a multiplier per primary node, zeroed with the gap when
the node loses its projection. It is not serialized (`FESlideLine::Serialize` leaves the point data
out), so a time step tried again starts from what the failed attempt left. `lnorm` uses square roots; `gnorm` is the change of the
root mean square gap since the last pass, and `gaptol` applies to it. The update runs only on a
pass that has not converged. No tension flag, smoothed form or skip. The constructor leaves
`m_atol` unset, so an input without `tolerance` reads an undefined value.

**The solver** (`FENewtonSolver::DoAugmentations`) asks every interface and constraint without
short-circuit, and reforms the stiffness after a pass only with `max_ups` 0 or `reform_augment`.

**Across steps.** An interface declared in a step stops acting at its end; one declared in step 2
starts from step 1's state with zero multipliers. FEBio's `face_data` log reads the first interface
on a surface, so it repeats the step-1 interface's last values through step 2.

## 4. What is built

| Piece | File | As built |
| --- | --- | --- |
| Per-node prescribed values | `constraints/prescribed.py`, `discretization/fields.py` | A number, or a scalar map named by `type="map"` or by a math expression that is only its name. Map and condition must list the same nodes in the same order, else refused; general expressions refused. A host array, no gradient (F6) |
| Edges | `model/model.py` (`Mesh.edge`) | line2 only |
| Fixed rigid parts | `constraints/rigid_parts.py`, `constraints/rigid.py` | `RigidGeometryPart` (alias `FixedRigidPart`) adds no force, stiffness or mass; its nodes stay in the field table, fixed. A body moved by the input is geometry too ([constraints.md](constraints.md), section 6) |
| `slide-line` | `constraints/slide_line.py` | `SlideLine`: penalty on a load curve; the exact tangent, or `slide_line_tangent="febio-4.13"`. Blocks in a matrix of their own, since their pattern follows the projection. `SlideLineAugmented` for AUGLAG. The secondary line may be a beam part of either form ([beams.md](beams.md)): the force is on the displacements of its nodes, none on their rotations. May be declared in a step. Refused: `seg_up` other than 0, AUGLAG without `tolerance`, an edge with no segments, unread settings. Gradient: with respect to the penalty |
| `sliding-elastic` | `contact/sliding_elastic.py` | `SlidingElastic`: penalty, one pass, no friction, `tension` 1, quad4 primary facets, tri3 or quad4 target facets on a fixed rigid body, either orientation. Candidates from FEBio's octree of the target (`contact/octree.py`), its leaves found with a `wp.Bvh`; `search = "all"` tries every leaf and chooses the same facets. Blocks in the fixed pattern. `SlidingElasticAugmented` for AUGLAG, with FEBio's release beyond `search_radius`. The penalty form does not release there: a point keeps its kept facet ([deviations.md](deviations.md), row 8t); `smooth_aug` 1 on shells as FEBio runs it; may be declared in a later step. A target that moves goes to `contact/sliding_pair.py`. Gradient: with respect to the penalty |
| Outputs | `elements/brick_domain.py`, `analysis/steps.py`, `results.py`, `io/xplt.py`, `output/registry.py` | Lagrange strain as a kernel on the State; `contact gap`, `pressure`, `traction`, `force`; `Term.nodal_force` ([output.md](output.md), section 3.10) |

Both augmented terms keep their multipliers at a converged time step, restore them on a retry and
write them to the restart record. **Differences from FEBio** are rows 8a (F1), 8b (F2), 8c (F3), 8t (release in the penalty form)
and 8aa (the slide line's multipliers on a retry) of [deviations.md](deviations.md). In step 2 of `se_al_two_steps` this code writes zeros for a
surface whose interface no longer acts, where FEBio repeats the step-1 values.

## 5. Standing measurements

Numbers no test asserts. "Capped": `dtmax` a tenth of the step size, 10 retries, the step halved on
a failure, 1,000 steps. Positions: final leaflet nodes at the 95th percentile against FEBio 4.13.0
with Pardiso on 8 threads.

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| Public inputs, capped; FEBio's contact form, then the smooth form | HLHS 0.009, 0.010 mm, 194 s, 159 s against FEBio's 573 s, no failed step. Mitral 0.010, 0.015 mm, 769 s, 628 s against 2,862 s, no failed step. CAVC 0.018, 0.019 mm, 693 s, 631 s against 3,310 s, with 16 and 14 failed steps repeated smaller (F7). Median first principal strain within 2e-4. No leaflet facet crosses another in any state checked | `FINESSE_*.feb`, project 137 | One Quadro RTX 8000, `"cudss-reuse"` | FEBio `e4df3f8` | not recorded (2026-11-28) | |
| Inputs as published | HLHS 0.015 mm, 35 s against 81 s; FEBio ends the mitral input with an error at 87 percent of the time, hence the cap | `FINESSE_*.feb` | One GPU | FEBio `e4df3f8` | not recorded (2026-11-28) | |
| Target search, hierarchy of facets (before the octree) against every facet | Same facets; 83 ms to 3 ms per update, 12,960 points against 4,820 facets | HLHS | One GPU | | not recorded (2026-11-28) | |
| Gradient through HLHS (110 dynamic steps, 159 parameters, mean first principal strain) | Reverse sweep 22 s after a 35 s run. Against whole-run differences: pressure 0.4 percent, nodal forces 1.1 percent, a penalty about 10 percent (section 8) | HLHS | One GPU | | not recorded (2026-11-28) | |
| Augmented Lagrangian on the three valves | `smooth_aug` 1 is the penalty run; `smooth_aug` 0 diverges once the penalty switches on, in FEBio too; `gaptol` cannot be met while the penalty is zero | `FINESSE_*.feb` | | FEBio `e4df3f8` | not recorded (2026-12-08) | [record](../../findings/2026-12-08_finesse-valves-augmented-lagrangian.md) |

## 6. Decision points

| Id | Question | Decision | Decides |
| --- | --- | --- | --- |
| F1 | Slide-line tangent; FEBio 4.13.0's `eps w c c^T (I - t t^T)` is the derivative only inside a segment of a fixed line with no multiplier | The exact Hessian of the energy by default, `"febio-4.13"` as a setting. Settled: FEBio linearizes the force since `e71ed38` (Steve Maas, issue 70) | Steve |
| F2 | Sliding-elastic tangent: FEBio's slip-branch stiffness, or the exact derivative of FEBio's force with the facet held | The exact derivative, no setting for FEBio's. Iteration counts differ, more with the augmented form. Open | Steve, Jeff |
| F3 | The search window. FEBio takes candidates from octree boxes within the search radius and does not test the distance ahead of the point, so what is drawn from beyond the radius depends on the boxes | FEBio's octree for a fixed target, though its manual says a projection beyond the radius is ignored. Open: whether FEBio means it so, and the moving secondary surface (row 8c) | Steve |
| F4 | A fixed rigid body | Geometry only; it stays so beside the rigid bodies with unknowns of [rigid_bodies.md](rigid_bodies.md) | Steve |
| F5 | Jumps at a change of facet (section 8) | As FEBio for results compared with FEBio; a smoothed projection, as the smooth contact tier has, to explore before valve-size gradients are relied on. Open | Jeff, Warp team |
| F6 | Prescribed values and penalties as design variables | Device arrays with gradients: done for the penalties; the nodal map is a host array. Open | Warp team |
| F7 | CAVC steps that do not converge late in the penalty ramp; FEBio gets through by reforming its stiffness within the step | (a) Repeat smaller, as now; (b) find the cause, likely a point's facet switching between iterates; (c) a smoothed projection (F5). Proposed (b), then (c); not investigated | Steve, Jeff |

## 7. Verification

FEBio 4.13.0 at `e4df3f8` unless named; references in `references/small_problems`, all generated.
Each test's docstring holds the quantity compared and its tolerance.

| Cases | What they exercise | Test |
| --- | --- | --- |
| `sh_annulus_map` | Nodes following per-node maps; FEBio's iteration counts | `tests/test_prescribed_nodal_map.py` |
| `sl_fixed_curve`, `sl_moving_curve`, `sl_smooth_step` | Slide line to a fixed and a deformable line, a `SMOOTH STEP` penalty; FEBio's counts with `"febio-4.13"`. On `sl_smooth_step` one time step ends one iteration apart, its residual at round-off beside `min_residual` | `tests/test_slide_line.py` |
| `sl_al_fixed_curve`, `sl_al_moving_curve` | Augmented slide line against FEBio at `e71ed38`: every report, iterations within two for the same round-off; neither nears zero gap | `tests/test_slide_line_auglag.py` |
| `sl_beam_target`, `_soft`, `_stiff`, `_nonsym`, `sl_beam_static` | A shell edge onto a curve of free beams (dynamic, three penalties) and of beams held at the ends, against FEBio at `a2a2bdac`; tangent on the beam nodes; a restart (`tests/test_restart_standing.py`) | `tests/test_slide_line_beam.py` |
| `sl_two_steps_second`, `sl_two_steps_first`, `sl_al_two_steps` | A slide line declared in step 2, from the deformed state (also augmented), and in step 1, let go in step 2 | `tests/test_slide_line_beam.py` |
| `se_patch_to_target`, `_flipped`, `se_patch_to_quad_target` | tri3 and quad4 targets, either orientation; force against NumPy, tangent against differences, hierarchy against every leaf | `tests/test_sliding_elastic.py` |
| `se_short_radius`, `_quad`, `_flipped` | A target farther away than `search_radius`: points drawn from beyond it on one side of the ray and limited by it on the other | `tests/test_search_radius.py` |
| `se_patch_to_target` | Strain components and principal strains | `tests/test_strain_and_contact_output.py` |
| `se_al_patch_to_target`, `_quad_target`, `se_al_smooth_shells`, `se_al_dome_gaptol`, `se_al_two_steps` | The augmented form against FEBio's reports (`febio/se_al_reports.json`), not its iteration counts (F2); the `face_data` of `se_al_two_steps` in step 1 only (section 4) | `tests/test_sliding_elastic_auglag.py` |
| `se_plot_patch_to_target`, `se_al_plot_patch_to_target` | Contact variables against FEBio's plot file; `Term.nodal_force` summed is `contact force` | `tests/test_sliding_elastic_outputs.py` |
| `se_patch_to_target`, `sl_moving_curve`, dynamic | Gradients over steps against whole-run differences | `tests/test_finesse_gradients.py`; `examples/finesse/recover_pressure_and_penalty.py` |

FEBio's test suite has no penalty `slide-line`, tension flag or nodal-map prescribed value.

### In a dynamic run

With FINESSE's solver settings and a fixed time step, Lee-Sacks shells pulled to a tri3 target
(`se_dyn_cantilever`, `se_al_dyn_cantilever`, `se_al_dyn_late`, `se_al_dyn_patch_maxaug2`,
`se_al_dyn_cantilever_long`; `generate_sliding_auglag_dynamic.py`;
`tests/test_sliding_elastic_auglag.py`, `DynamicAgainstFEBio`):

- **Augmenting in every time step of a dynamic run can be unstable**, in FEBio as here: the
  multipliers wind up while inertia keeps the gap open. Both codes fail
  `se_al_dyn_cantilever_long` at the same time step after the same reports, so it has no stored
  reference; each other augmented input fails in FEBio a little after it ends.
- **The cases avoid** a target overhanging the shells by less than a step's motion (F3) and an
  iterate with a negative Jacobian, which FEBio passes and the different iterates here do not (F2).
- **With the auto-stepper** step sizes follow the iteration counts, so runs cannot be compared
  report by report.

### FEBio with the corrected slide-line stiffness

FEBio's develop commit `e71ed38` replaces `ContactNodalStiffness` of the slide line with the
linearization of its force: the penalty part, the geometric part for a nonzero traction, and the
change of the closest point inside a segment. Built beside the pinned build (GCC 11.5, skyline
solver, one thread); iterations over ten steps. The stored penalty references stay 4.13.0's.

| Case | FEBio 4.13.0 | Here, `"febio-4.13"` | FEBio at `e71ed38` | Here, `"exact"` | Displacement against `e71ed38` |
| --- | --- | --- | --- | --- | --- |
| `sl_fixed_curve` | 105 | 105 | 47 | 47 | 4.1e-12 |
| `sl_moving_curve` | 111 | 111 | 47 | 47 | 3.8e-12 |
| `sl_smooth_step` | 105 | 105 | 47 | 48 | 4.1e-12 |
| `sl_fixed_curve`, penalty 8 | fails at time 1 | fails at time 1 | 45 | 45 | 3.8e-12 |
| Suite `co61` (augmented; not run here) | 71 | | 59 | | |

## 8. Gradients, and where they are limited

| Point | Statement |
| --- | --- |
| Held fixed | Each point's target facet and each slide-line node's segment at the converged state, as contact pairs are (decision S3 of [sensitivity.md](sensitivity.md)) |
| Parameters | Each penalty (`parameters()`), and with them every other parameter of the system |
| Strain as objective | `lagrange_strain(state)` of the domain, on a tape |
| Jump at a change of facet | A point keeps its facet while the ray meets it within `search_tol`, then takes another; the gap steps, and on a tri3 target the normal too, as in FEBio. HLHS converges at `dtol` 1e-3 and stalls partway at 1e-7. For a penalty, changes of facet put jitter of about 1e-4 in the output, so a whole-run difference is steady only at steps of 10 to 20 percent: the sweep gives the trend for a penalty, no more (F5) |
| Augmented forms | Refused by the adjoint (`adjoint_ready` False on `SlidingElasticAugmented` and `SlideLineAugmented`) until gradients with multipliers are designed (AM6): the derivative wanted differs for an objective that reads the enforcement force and one that does not |
| Not built | The nodal map as a design variable; gradients with respect to the target geometry; a gradient through the capped runs |

## 9. Reserved

- For a fixed rigid target: friction, shell bottoms, `smooth_aug` 1 on a primary of solids, tri3
  primary facets, two passes, `auto_penalty`, `offset`, `tension` 0. For a target that moves, all
  but shell bottoms and the augmented form are built, with FEBio's stiffness
  ([contact.md](contact.md#sliding-elastic-between-two-deformable-bodies)).
- Three-node edges; `seg_up`.
- General math expressions for prescribed values.

## 10. Depends on

The `Term` contract of the run path; the contact potential for leaflet self-contact
([contact_in_run.md](contact_in_run.md)); the reverse sweep ([sensitivity.md](sensitivity.md)); a
non-symmetric solve and, for the valves, cuDSS with a grow-only pattern
([linear_solve.md](linear_solve.md)).

**Part ids** cited by code, tests and the references README: AM1, the reading of section 3; AM2,
`SlidingElasticAugmented` and its static cases; AM3, `SlideLineAugmented` and `sl_al_*`; AM4, the
contact outputs and `Term.nodal_force`; AM5, the dynamic cases and the valve runs; AM6, gradients
with multipliers, not designed.
