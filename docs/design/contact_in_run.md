# Contact in the run

How FEBio's `contact potential` and `edge-to-surface contact potential` act in a run: where their
points come from, how they sit among the terms, where their tangent goes, which form of the law
runs, and what a converged state reports. The law, the pair search and the pair multiplicity are in
[contact.md](contact.md) and are not restated; the run loop is [run_path.md](run_path.md),
activation by step is [steps.md](steps.md). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **The interface is a `Term`** (`ContactPotentialInRun`, `contact/in_run.py`). `update` writes the
  stiffness and finds the pairs at every iterate, `residual` adds the contact force as an external
  force, and the tangent goes into a matrix of its own (`contact_matrix`), which the system adds to
  the structural matrix before the solve. The structural pattern never changes.
- **Three forms of the law**, chosen by the run choice `contact`: `"febio-dev"` (the default,
  FEBio develop's since `95d1998a`: reference weights), `"febio-4.13"` (FEBio 4.13.0's: current
  weights, for the stored references) and `"smooth"` (this code's, for gradients; the type `smooth
  contact potential` of an input asks for it too). One value governs both interfaces.
- **With FEBio's forms**, `w_tol` and `R0_min` activate element pairs as FEBio does, and the line
  search decides the step. **The smooth form** has no normal test, excludes pairs by topology and
  reference distance, places points by facet size, keeps its pair list with a margin, and cuts a
  step in which a node moves farther than `R_out`.
- **Every converged state** reports FEBio's contact gap, pressure, traction and area, and this
  code's reference contact area, pair count, energy and count of intersecting facet pairs.
- **Refused:** `check_intersections`; facets other than quad4 and tri3; a surface without facets;
  `w_tol` on the smooth type; a `laugon` word other than `PENALTY`; a load curve on any setting but
  `kc`. Not built: the projected tangent as a fallback; gradients in the radii and the exponent.

## 2. Where contact sits in one iteration

```mermaid
flowchart TB
    subgraph build["When the system is built"]
        pairs["Surface pairs of the model"] --> points["Contact points on each surface<br/><i>contact/points.py</i>"]
        rec["contact potential record"] --> params["from_febio_block<br/><i>contact/potential.py</i>"]
        points --> term["ContactPotentialInRun, one per interface"]
        params --> term
    end

    subgraph iter["Each Newton iteration"]
        upd["update: kc at this time, positions,<br/>pair search on the device<br/><i>smooth form: list kept with a margin</i>"] --> res["residual: pair forces to nodes<br/>(none on rigid nodes with unknowns)"]
        res --> lin["contact_matrix: pair blocks"]
        lin --> kc["Contact matrix<br/>pattern follows the pairs"]
        ks["Structural matrix<br/>pattern fixed"] --> sum["Sum, mask, solve, line search"]
        kc --> sum
        sum --> guard{"Smooth form or contact_step_limit:<br/>a node moved beyond R_out?"}
        guard -- yes --> cut["Reject, cut the step"]
        guard -- no --> next["Next iterate"]
    end

    term --> upd
    step["Step driver<br/>which interfaces act in the step"] -.-> upd
    next --> conv["Converged: pairs held for the adjoint"]
    conv --> outs["Per state: gap, pressure, traction, area;<br/>pairs, energy, intersecting facet pairs"]
```

## 3. What FEBio does

From `FEBioMech/FEContactPotential.cpp`, `FEEdgeToSurfaceContactPotential.cpp`,
`FESolidSolver2.cpp`, `FECore/FEModel.cpp` and `FEAnalysis.cpp` at `e4df3f8` (4.13.0), and
develop at `95d1998a`, `a2a2bdac` and `32f11dd1`. This is our reading of the source.

| Item | FEBio |
| --- | --- |
| Ownership | The interface owns its two surfaces, its search and its law |
| Update | `FEContactPotential::Update` recomputes the surface points, rebuilds the search (through `a2a2bdac` a grid with a cell size from `R_out`; since `f1a2b86` bounding volumes grown by `R_out`; the same pairs for quad4 and tri3), derives the constants of the law from the current `kc` (its load curve applied), and rebuilds the list of active element pairs |
| Gates | Element e2 is active for primary element e1 when one point pair of the two is within `R_out`, at least `R0_min` apart in the reference, and |e · n| ≥ `w_tol`, e its unit vector and n the current normal of the primary point (`FEContactPotential::Update`). Every point pair of an active element pair is then summed (`ElementForce`), through 4.13.0 with no test of its own; develop since `f1a2b86` leaves out one closer than `R0_min` in the reference |
| Weights | 4.13.0: the current Jacobian `m_Jt w`, not differentiated. Develop since `95d1998a`: the reference `m_J0 w` in force and stiffness, the output traction scaled by `m_J0 / m_Jt` so it stays per current area |
| Force and stiffness | `ContactForces` and `ContactStiffness` in the solver loop, after the domains and loads. The force is assembled by `FEGlobalVector::Assemble(lm, fe)`, which skips the negative equations of rigid nodes; the stiffness reaches a rigid body through `FERigidSolver::RigidStiffnessSolid` |
| Matrix profile | `BuildMatrixProfile` adds the active pairs to the global profile |
| Threads | Through `a2a2bdac` the OpenMP pragma on `LoadVector` is commented out, so the contact force runs on one thread; since `f1a2b86` it runs on several, and the order of its sums can change from run to run |
| Activation | An interface declared in a step acts in that step (`FEAnalysis::Activate`, `Deactivate`); one outside the steps acts throughout |
| Outputs | The gap of a primary point is the distance to the first passing point of each element that no earlier point of its facet has found, the smallest of those (`Update`), so not the smallest pair distance ([output.md](output.md#32-gap-pressure-and-area-of-a-contact-potential)). The traction `m_tc` and its magnitude, the pressure. The contact area sums the current areas of the points whose traction is not zero (`FEContactPotentialSurface::GetContactArea`) |
The edge-to-surface variant is in section 9a, `laugon` in 9d, `check_intersections` in section 6.
The open mitral input (`P2Prolapse_Mitral.feb`, project 134) has one self-contact interface with
`kc` 2, `p` 4, `R_in` 0.2, `R_out` 0.5 and `w_tol` 0.6.

## 4. How contact joins a run

| Connection | As built |
| --- | --- |
| Points | From the model's `SurfacePair` (a pair of part lists is the boundary of the parts, [model.md](model.md), section 4), FEBio's rules in FEBio's order. A point moves with the `displacement` entries of its facet's nodes: for a shell, its front face |
| Term | `update` runs the pair search once per iterate; the force is external, FEBio's sign (K1) |
| Tangent | `contact_matrix(free)`: the pair Hessian, constrained rows and columns zeroed, which `System.constrained_matrix` adds; the block buffer keeps its pattern (K2). Prescribed and rigid nodes: sections 9b and 9c |
| Activation | At step boundaries ([steps.md](steps.md)); `bk_two_step_contact` holds it |
| Gates | With FEBio's forms and `w_tol` or `R0_min` above zero, FEBio's element-pair activation: the list holds every point pair in range that topology does not exclude, and `flag_pairs_by_element` (`contact/search.py`) writes how often FEBio sums each, 0 or 1 between two surfaces and 0 to 2 in self-contact (K3); with `"febio-dev"` 0 for a point pair within `R0_min` |
| `kc` | A device array of one number, the parameter `"name.kc"`; a load curve is a factor beside it, and `_stiffness_table` writes `max(kc factor, 0) scale / R_out^p` per pair class at each update, on the tape when there is one |

**The forms of the law** (`TIERS`, `tier_of`). A `contact potential` runs FEBio's law as `contact`
names it; a `smooth contact potential` runs `"smooth"`; `contact="smooth"`, in `--preset
febio_warp`, runs every contact potential so. An input runs as FEBio runs it by default (issue 70),
and a run says when its contact model is not FEBio's. `contact="febio"` is refused with a message
naming both FEBio values ([deviations.md](deviations.md), rows 5 and 5a;
[beyond_febio.md](beyond_febio.md) A8).

| Setting | `"febio-dev"` | `"febio-4.13"` | `"smooth"` |
| --- | --- | --- | --- |
| Weights | Reference | Current, not differentiated | Reference |
| `w_tol` | The input's, per element pair | The same | None |
| Exclusion | Neighbors (`exclude_neighbors` 1 unless set) and the input's `R0_min`, per element pair and per point pair | The same, `R0_min` per element pair only | Neighbors and `R0_min` per point pair, raised to at least `SMOOTH_EXCLUSION` (1.5) times `R_out` where the surfaces share nodes, after Kamensky et al. 2018, `R_self` ([contact.md](contact.md#references)) |
| Points on quad4 | FEBio's rule | FEBio's rule | A sub-lattice at spacing `SMOOTH_POINT_SPACING` (1.0) `R_out` on facets longer than twice that |
| Pair list margin | `FEBIO_SKIN` 0: found again at every update | The same | `SMOOTH_SKIN` 0.2 `R_out` |
| Step limit | Off unless `contact_step_limit="R_out"` | The same | On |

The two smooth constants rest on finding records: the
[exclusion distance](../../findings/2026-11-28_smooth-contact-exclusion-distance.md) and the
[points by facet size](../../findings/2026-11-28_smooth-contact-points-by-size.md). Why the step
limit is off for FEBio's forms, and why the preset takes the smooth form, is the
[mitral closure under each form](../../findings/2026-12-01_mitral-closure-contact-forms.md).

The list with a margin is kept while no point has moved farther than half the margin; the pairs it
adds are beyond `R_out` and add nothing, and the contact pattern stays across iterates
([deviations.md](deviations.md), row 20a; `PairListMarginTests` of `test_contact_potential`).
Between two surfaces that share no node `R0_min` stays the input's, so separate bodies that start
close can still meet.

The run choice `contact_pattern` belongs to edge-to-surface sliding contact: [contact.md](contact.md#edge-to-surface-sliding-contact-febios-form).

The coverage report (`inspect_contact`) also refuses a surface pair that does not resolve and a
surface without facets, where FEBio stops too. It refuses by name a load curve on a setting other
than `kc` (`curves_not_followed`, `coverage.py`): FEBio follows one on `p`, `R_in`, `R_out`,
`R0_min` and `w_tol` and stops on one on the rest. The search, the kept list, the exclusion and the
step limit here take these as constants. Refused on `kc`: a controller the input lacks, and a curve
on an earlier entry of two when the last has none, which FEBio keeps.

## 5. What Warp provides

| Piece | Use |
| --- | --- |
| `wp.HashGrid` (float64) | The pair search, the gap output and the intersection check |
| `bsr_set_from_triplets` | The contact matrix from the pair blocks |
| `bsr_axpy` | The sum of the structural and contact matrices |
| `bsr_mv` | `apply_own_tangent` |
| `wp.Tape` | The tangent check, the measures' gradients and the `kc` table |

## 6. Smooth measures and surface checks

Pieces cited elsewhere: 6, contact in the adjoint (section 9); 7a, the smooth measures (below); 7b,
not built: a smooth minimum over regions and a distance-based leak term with a gradient before
contact (section 10).

**Smooth measures** (`contact/objectives.py`, [beyond_febio.md](beyond_febio.md) A9). FEBio's
contact area is a sum of step functions, with a gradient zero almost everywhere. The measures are
`contact energy`; `contact force`, the sum of the pair force magnitudes; and `soft contact area`,
the sum over points of a t² / (t_0² + t²), t the point's traction and t_0 a scale reported with the
value, which tends to the reference contact area as t_0 goes to zero. Gradients are given with the
smooth form only: FEBio's normal test switches pairs at a nonzero force (`test_contact_objectives`).

### Do facets pass through each other?

The potential acts between points. Where facets are larger than `R_out`, an edge of one facet can
pass between the points of another unseen. FEBio's `check_intersections` cuts the step and is
refused here; `contact/intersections.py` counts instead. Triangles (a quad is two) that share no
node are candidates through a float64 `wp.HashGrid` on their centroids, and a pair counts when an
edge of one passes through the inside of the other, its ends strictly on opposite sides of the
plane; nearly coplanar neighbors, which `wp.intersect_tri_tri` reports, do not count, and a facet
listed twice is tested once. Every converged state carries `intersecting facet pairs`; the count
does not act on the solution ([beyond_febio.md](beyond_febio.md) A10; `test_contact_intersections`).

With FEBio's 2 x 2 points, opposing leaflets of the open mitral input crossed briefly where facets
are three times `R_out` across, so the smooth form places points by facet size
(`quad_facet_points_by_size`; [record](../../findings/2026-11-28_smooth-contact-points-by-size.md)).
FEBio's forms keep FEBio's rule.

### One surface under two names

An input may name one set of facets as two surfaces, primary and secondary; the public FINESSE
inputs (project 137) do so for leaflet self-contact. FEBio excludes an element pair by shared nodes
and by `R0_min` whichever surface each element is listed under (`FEContactPotential::
BuildNeighborTable`, `Update`), and the search here does the same, but for a facet listed twice with
its nodes in another order under `exclude_neighbors` 0 ([deviations.md](deviations.md), row 5d). Between two surfaces that share
nodes the smooth form's reference-distance exclusion applies as within one. The fold written with
two names runs as with one, in both forms (`OneSurfaceUnderTwoNamesTests` of `test_contact_in_run`
and of `test_contact_potential`), and as in FEBio, also with `exclude_neighbors` 0 (`cp_fold_*`,
`test_contact_names`). Since the smooth form has no normal test to hide a pair that
should not act, `build_system` reports any pair that acts in the undeformed state
(`pairs_in_reference_state`). The FINESSE runs in both forms are in
[shape_enforcement.md](shape_enforcement.md).

## 7. Decision points

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| K1 | Residual sign of the contact term | FEBio's in a run; the term of the law on its own keeps its own ([contact.md](contact.md) N5) | One convention for all terms of a run | Steve |
| K2 | Where contact blocks go | Their own matrix, summed with the structural one. Not taken: one matrix with its pattern rebuilt; the two as one operator (not measured) | The structural pattern map stays valid for the run | Warp team, Ryan |
| K3 | The `w_tol` and `R0_min` gates | Per element pair with FEBio's forms, and `R0_min` per point pair too with `"febio-dev"`, as FEBio; per point pair for the law on its own; in the smooth form no `w_tol`, and `R0_min` per point pair | FEBio's rule; `bk_contact_potential_w_tol` and `bk_contact_potential_r0_min` agree only with it | Steve |
| K4 | Contact and gradients | Pairs held at each converged state; the pair search not differentiated | The gates and the list are not differentiable | Warp team, Steve |
| K5 | Line search | FEBio's, in the Newton step | Without it, and with FEBio's exclusion, the closure stops at time 0.0071 | Steve |
| K6 | Self-contact exclusion of the smooth form | Neighbors and reference distance 1.5 `R_out`, which do not depend on the solution. Not taken: a smooth weight on the normal | [Record](../../findings/2026-11-28_smooth-contact-exclusion-distance.md); the distance is tied to `R_out`, not to the mesh | Jeff, Steve, Warp team |
| K7 | Contact weights | Reference, as FEBio develop since `95d1998a` (`"febio-dev"`, the default); current with `"febio-4.13"`, for both interfaces | Steve Maas identified the current weights as a bug; with reference weights the force is the gradient of an energy and the tangent its derivative (`test_force_is_the_gradient_of_an_energy_and_the_tangent_its_derivative`); with current weights the tangent is off by about a quarter on the fold | Steve, Jeff |
| K8 | The step limit | On for the smooth form; off for FEBio's forms unless `contact_step_limit="R_out"`. A step scaled to a fraction of `R_out` is not built; full Newton had far fewer rejections than BFGS on three of four public valves | [Record](../../findings/2026-12-01_mitral-closure-contact-forms.md); [record](../../findings/2026-12-23_r-out-rule-reread.md); [deviations.md](deviations.md), row 6 | Steve |
| K9 | A FEBio reference for valve closure | **Open.** FEBio 4.9.0 (the stored run) and 4.13.0 end in an error at time 0.0135 on the open mitral input; FEBio develop passes it slowly. The comparison covers times up to 0.0135. Wanted: a closure input FEBio completes | FEBio 4.13.0 and develop reject `laugon` `PENALTY` as written (FEBio's commit `be761a8a1`, before 4.13.0) | Steve, MJ |
| K10 | The coaptation measure as an objective | **Open.** All three are built. Proposed: the soft contact area with t_0 a tenth of the transvalvular pressure where an area is meant; the force sum where the load is | What traction counts as contact is a clinical question; the soft area moves by tens of percent with t_0 ([record](../../findings/2026-11-28_soft-contact-area-traction-scale.md)) | MJ, Jeff |

## 8. Verification

| Test | What it compares |
| --- | --- |
| `test_contact_in_run` | `bk_contact_potential_patch` and `sh_self_contact_fold` against FEBio 4.13.0 (`"febio-4.13"`); the smooth form's settings, force, tangent and gradients; the step rule |
| `test_contact_febio_dev` | Eleven small inputs (two at `32f11dd1`) and suite `co62` against FEBio develop at `a2a2bdac`, every logged record; FEBio's total iterations on the block and edge inputs and the fold with `R0_min`, and per step on the patch and on `co62` |
| `test_febio_suite` | `co62`: steps, iterations and norm of FEBio 4.13.0 |
| `test_contact_names` | One surface under two names against FEBio develop, with and without the pairs of neighbors; a setting that is not read is refused by name |
| `test_contact_element_pairs` | Forces against FEBio's two loops written out; the self-contact count |
| `test_parameter_load_curves` | `bk_contact_potential_ramped_kc` against FEBio, and its `kc` gradient |
| `test_valve_closure`, `test_model_repository` | The open mitral input past first contact; whole valve runs against FEBio |
| Sections 6 and 9a to 9d | The tests named there |

`co62` is the FEBio test suite's only contact potential problem (commit `986005f`); it has no
shells, self-contact or second interface, which is why the small inputs stay.

**Standing measurements** (no test asserts these):

| Setting | Value | Input | Device class | Versions | Commit | Date |
| --- | --- | --- | --- | --- | --- | --- |
| FEBio's form (law of 4.13.0, `w_tol` per point pair) against the stored FEBio 4.9.0 run, to time 0.0135 | Contact starts at 0.00304 in both; leaflet first principal stress, median difference 0.49 %; contact area at FEBio's last time 90.2 against 89.7, summed from reference areas (93.9 against 89.7 from current areas, `ba363c0030075b959c6b450cb1105230b14fbafe`) | `P2Prolapse_Mitral.feb`, full Newton | Quadro RTX 8000, `cudss` | Not recorded | `1a352b7` | 2026-11-28 |
| `"febio-dev"` against FEBio develop at `a2a2bdac`, `tangent_scale` 1 on both | The same 260 step times and iterations in every step to time 0.01325; displacements within 2e-8 of the largest | `P2Prolapse_Mitral.feb` | Tesla P100, `--preset febio_warp` with `"febio-dev"` | Warp 1.20.0, cuDSS 0.8.0 | not recorded | 2026-12-03 |
| Weights alone switched, current to reference, this code against itself | Largest displacement change over largest displacement: 1.0e-2 `bk_contact_potential_patch`, 1.0e-3 fold, 5.7e-3 `vl_fold_truss_chords`, 1.8e-2 `bk_edge_on_plate`, 9e-16 `bk_contact_potential_w_tol` | The small cases | CPU | Not recorded | `379f6e9` | 2026-11-30 |

## 9. Gradients

The pairs are held at the converged state and the potential is differentiated through them (K4).
With the smooth form that is exact: pairs enter and leave at zero force and zero stiffness, and the
adjoint matches central differences of whole runs (`GradientThroughContactTests`). With
`"febio-dev"` the force and tangent are exact for the pairs held, but the normal test switches
pairs at a nonzero force. With `"febio-4.13"` the current weights are not differentiated and the
gradient would be off by 7 and 13 percent in two small cases, so it is refused where there are pairs
(`test_febio_form_gradient_does_not`).

`kc` is a parameter of the system, differentiated through the residual by the tape; a load curve
on it is a factor, which FEBio allows exactly because its law scales with `kc` (at `kc` <= 0 the
interface does nothing). An output that reads the tractions, as the measures of
`contact/objectives.py` do, also depends on `kc` directly; that part is not in the adjoint, so its
`kc` entry is wrong, and `CoaptationMeasures` warns and names it (`direct_parameters`). The other
entries are complete. `R_in`, `R_out` and `p` are not parameters. Gradients through a change of
pairs are reserved.

## 9a. The edge-to-surface contact potential

`contact/edge_to_surface.py`: an `<Edge>` of the mesh against a surface, from the pieces of the
surface potential: the same law, one pair class, the search at every update, the tangent in a matrix
of its own. Its weights follow the `contact` value.

| Item | FEBio | Here |
| --- | --- | --- |
| Edge points | The two nodes of each line2 element, weight 1, Jacobian half the length (`FE_LINE2NI`) | `segment_points(rule="nodal")` |
| Facet points | At the nodes, with the Jacobian there (`FE_QUAD4NI`, `FE_TRI3NI`) | `quad_facet_points(rule="nodal")`, `tri_facet_points(order="nodal")` |
| Exclusion | None | `exclusion="none"` |
| `w_tol` | Ignored, with a warning at `a2a2bdac` | No effect; the coverage report says so |
| `R0_min` | A distance per element pair at `a2a2bdac`, the edge segment primary | The same with `"febio-dev"` (`element_gate`); refused with `"febio-4.13"` and the smooth form |
| Pair at zero distance | `NegativeJacobianDetected`, the step cut | `update` returns `NEGATIVE_JACOBIAN`, the step cut |

`test_edge_to_surface` holds `bk_edge_on_plate` against FEBio, the force against FEBio's sum over
point pairs, the tangent, and the `kc` gradient (exact with reference weights only). **The smooth
form** (`smooth edge-to-surface contact potential`, or `contact="smooth"`) adds a wire `radius`,
Gauss points along the edge and points by facet size ([beams.md](beams.md); `test_beam_contact`).
**Refused:** a load curve on any setting, `kc` included; facets other than quad4 and tri3.

## 9b. Against a rigid surface that the input moves

The nodes of a rigid body that the input moves are prescribed, and FEBio moves K times their
increment to the first right-hand side of a time step (`FERigidSolver::RigidStiffnessSolid`).
`contact_matrix` zeroes the prescribed columns, so `apply_own_tangent` of both potentials forms the
tangent again, unmasked, at the start of the step and adds its product. It matters only in a time
step that starts with pairs between a free node and a moved one. `test_contact_moved_rigid` holds
`cp_strip_moved_block` (a clamped shell strip and a rigid block lifted and turned into it) against
FEBio develop step for step with `"febio-dev"`, and that the smooth form completes.

## 9c. On a rigid body with unknowns

FEBio assembles the force of either potential with `FEGlobalVector::Assemble(lm, fe)`, which skips
the negative equation numbers of rigid nodes, so the force never reaches a body with unknowns; the
stiffness does. Followed: `add_force_off_rigid_nodes` (`contact/in_run.py`) drops the force on
those nodes. `cp_strip_joined_block` (the block free on a revolute joint) takes FEBio develop's
iterations in every step ([rigid_bodies.md](rigid_bodies.md), section 15).

## 9d. `laugon` on the contact potential

A number is read and does nothing, as in FEBio, with a note in the coverage report
(`cp_patch_laugon`: FEBio's run with `laugon` 1). The word `PENALTY`, which the published mitral
input has and FEBio 4.13.0 refuses, is read as 0; another word is refused with FEBio's message
([deviations.md](deviations.md), row 5b).

## 10. Reserved

- Cutting the step on a facet crossing (`check_intersections`); the count is built.
- The projected tangent as a fallback when the full one gives no descent direction.
- Gradients in `R_in`, `R_out` and `p`, and through a change of pairs.
- Piece 7b: a smooth minimum over regions, and a distance-based leak term with a gradient before
  contact.
- Sliding contact with friction for devices beyond [contact.md](contact.md).
- The pair search under CUDA graph capture inside a run.

## 11. Depends on

The residual sign and the `Term` contract of [run_path.md](run_path.md). The questions on pair
multiplicity in self-contact and on `kc` across pair classes stay in [contact.md](contact.md) (N1,
N2).
