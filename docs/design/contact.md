# Contact

The contact laws and interfaces of `src/febio_warp/contact/`: FEBio's contact potential
(`FEContactPotential`, after Kamensky et al. 2018) as a law; FEBio's `sticky`,
`tied-node-on-facet`, `tied-elastic`, `sliding-elastic` between deformable bodies with friction, and
`edge-to-surface sliding contact`; and the closest point projection they share. The potential in a
run is [contact_in_run.md](contact_in_run.md); `sliding-elastic` on a fixed rigid target is
[shape_enforcement.md](shape_enforcement.md); this code's `edge-to-surface sliding` is
[beams.md](beams.md), section 12. The form is in [README.md](README.md#the-form-of-a-note).

## Summary

- **Every interface is FEBio's**, read at `e4df3f8` (4.13.0) or the develop commit named, and
  compared with FEBio runs. Each tangent is a matrix of its own.
- **One force, several settings:** `sticky`, `tied-node-on-facet`, `tied-elastic` and the stick of
  `sliding-elastic` are one spring to a kept facet point.
- **The potential** is FEBio develop's law by default (`contact="febio-dev"`), 4.13.0's with
  `"febio-4.13"`, and a smooth form of this code with `"smooth"`.
- **Gradients:** the potential, `sticky` and `tied-node-on-facet` with their anchors held, and the
  edge-to-surface sliding contact with its pairing held. Refused: `tied-elastic`, `sliding-elastic`
  between deformable bodies, friction.

## At a glance

```mermaid
flowchart LR
    pts["ContactPoints"] --> search["PairSearch"] --> pot["ContactPotential"] --> run["Newton:<br/>a matrix per term"]
    cp["closest_point"] --> anch["AnchoredPoints:<br/>sticky, tied"] --> run
    cp --> e2s["EdgeToSurfaceSliding"] --> run
    ray["ray along the normal"] --> pair["SlidingElasticPair,<br/>TiedElastic"] --> run
```

## What is implemented

| File | Content |
|---|---|
| `points.py` | `ContactPoints`; Quad4 points (FEBio's 2x2, `higher-order` 4x4, a lattice, a lattice on large facets only), Tri3 (1, 3, 7), segments, nodes |
| `search.py` | `PairSearch`: float64 `wp.HashGrid`, count and fill, one host overflow check; exclusions, `w_tol`, pair classes, FEBio's element-pair gates (`flag_pairs_by_element`), a list margin |
| `potential.py`, `enforcement.py`, `interface.py` | The law, pair energy, force and Hessian (full or PSD-projected), BSR assembly, `from_febio_block`; `ContactPotentialTerm`; the `ContactInterface` seam, after `FEContactInterface` as in Ryan Black's FEBio-MFEM framework (github.com/JolleyLab/FEBioMFEMiFSI); used by `ContactPotentialTerm`, not by run terms |
| `in_run.py`, `edge_to_surface.py`, `gap.py`, `objectives.py`, `intersections.py` | In a run ([contact_in_run.md](contact_in_run.md)) |
| `closest_point.py`, `anchored.py`, `sticky.py`, `tied.py` | FEBio's projection; `AnchoredPoints`, `Sticky`, `StickyAugmented`, `TiedNodeOnFacet` |
| `tied_elastic.py`, `sliding_pair.py`, `sliding_friction.py` | `TiedElastic`; `SlidingElasticPair` and its friction |
| `edge_to_surface_sliding.py`, `edge_friction.py` | FEBio's edge-to-surface sliding contact; friction on it ([beyond_febio.md](beyond_febio.md) A25) |

## Conventions

* A pair distance is `|x_j - x_i| - radius_i - radius_j`; with zero radii the law is FEBio's. For a
  FEBio-equivalent wire the radius is zero and goes into `R_in`.
* `weight` is the reference Jacobian times the rule weight, FEBio develop's since `95d1998a`.
  `weight_mode="current"` gives 4.13.0's, not differentiated, so the force is then not the energy's
  gradient ([deviations.md](deviations.md), row 5a). `kc` is unscaled, as in FEBio.
* Kernels use `s = r / R_out`; the units are the input's.
* Selection is apart from evaluation. Nothing between `build_pairs(sync=False)` and
  `check_overflow()` touches the host; that body is graph-captured (`test_contact_potential`, GPU).

## FEBio equivalence: what the source says

`FEBioMech/FEContactPotential.cpp` and `FEEdgeToSurfaceContactPotential.cpp` at `e4df3f8`, develop
`95d1998a` and `a2a2bdac`.

* Points are facet Gauss points (2x2 per quad, 3 per triangle; 16 and 7 with `higher-order`); the
  edge variant's are at the nodes of lines and facets (FE_LINE2NI, FE_QUAD4NI, FE_TRI3NI), since
  a surface constraint's surface uses nodal integration (`FESurfaceConstraint::UseNodalIntegration`).
* Weights: `m_Jt w`, current and not differentiated, through 4.13.0; `m_J0 w` since `95d1998a` and,
  for the edge variant, `a2a2bdac`, which also makes `R0_min` a distance, warns that `w_tol` is
  ignored, and cuts the step on an active pair at zero distance.
* The tangent is the full pair Hessian. `exclude_neighbors` is 1 unless set: element pairs sharing a
  node are skipped. `R0_min` and `w_tol` (against the primary point's current normal) are
  element-pair gates: one passing point pair activates the element pair, summed without further test
  through 4.13.0; since `f1a2b86` point pairs within `R0_min` are left out of the sum.
* **Pair multiplicity.** `Update` activates element pairs from each primary element and
  `ElementForce` adds each to both elements, so where one surface is both primary and secondary a
  self-contact pair enters twice against an unordered sum.

**Where this code differs.** `ContactPotential` on its own applies `R0_min` and `w_tol` per point
pair, passing `w_tol` if either normal passes. In a run with FEBio's law the gates are FEBio's and
each pair carries how often FEBio sums it, 0 to 2 ([deviations.md](deviations.md), row 5;
`test_contact_element_pairs`); without the gates self-contact is `scale=2` on the class (N1). The
edge variant ignores `w_tol`, as FEBio does. `check_intersections` is refused.

## The anchored-point term

`contact/anchored.py`; decision W3 of [valve_workflow.md](valve_workflow.md#8-decision-points),
option (c), for points at nodes.

**One force** ([valve_workflow.md](valve_workflow.md#41-the-same-contacts-read-from-febios-source-and-its-test-suite),
section 4.1). A spring of stiffness penalty times area between a primary point x and a point q(r, s)
of a secondary facet whose coordinates are kept once chosen, the anchor. With g = x - q, t = penalty
g; force -A t on the point and +A H_l(r, s) t on facet node l; stiffness A penalty N N^T (x) I,
N = (1, -H_0, ..., -H_3), exact, symmetric and constant with the anchor held.

| Setting | `sticky` | `tied-node-on-facet` | `tied-elastic`, stick of `sliding-elastic` (own terms) |
| --- | --- | --- | --- |
| Points | Primary nodes | The same | Integration points |
| Anchor | Closest point projection | The same, `special` | A ray along the normal |
| Chosen | On crossing, every update | At activation | At activation; or each time step |
| Released | Above `max_traction` | Never | Never; or on slip, in tension |
| Gap held | `gap_offset` along the reference normal | Shell offset along the current facet normal | The activation gap; or `offset` |
| Area | Reference, per node | The same | Current, per point |

**The anchors** are history: those of the state being solved and of the last converged state, and in
a kept State's record `{"facet": (P,) int32, "where": (P, 2) float64}` (facet -1 when free), with
`"multiplier"` (P, 3) for AUGLAG.

**Gradients.** The adjoint at a kept State puts its anchors back first (`HISTORY_HELD`; decision S3
of [sensitivity.md](sensitivity.md)), giving the equilibrium's gradient with the anchors held: the
run's derivative for `tied`, not for `sticky`, whose anchors move with a parameter
(`test_gradients_through_anchors`). Refused: a State without its record; a shell offset, whose
stiffness leaves out the turning normal. Checked on the penalty form only.

## Sticky contact (penalty form)

`contact/sticky.py`, `tests/test_sticky.py`. The grasp of the published mitral clip repairs
([valve_workflow.md](valve_workflow.md), sections 4 to 4.2).

**What FEBio does** (`FEBioMech/FEStickyInterface.cpp`, `FECore/FEClosestPointProjection.cpp`,
`FECore/FESurface.cpp` at `e4df3f8`):

| | FEBio | Where |
| --- | --- | --- |
| When | Every update: at a time step's start with the last converged positions and the new parameters (`FESolidSolver2::PrepStep`), after every iterate and line-search trial | `Update` |
| Point | The node moved by `gap_offset` along its nodal normal, computed once at initialization: **it does not turn with a rotating primary** | `FESurface::UpdateNodeNormals` |
| Projection | Free nodes only, penalty not zero (also on a load curve); **no search radius** | `Project` |
| Attach | nu . (q - x) > -`snap_tol`, nu the facet normal at q; facet and (r, s) kept. `flip_secondary` reverses nu in the tests only | `Update` |
| Force | t = penalty g with A the reference area at the node, facets integrated at their nodes: the result depends on the primary mesh | `LoadVector` |
| Activation | Attachments cleared and tested once without `snap_tol` when the step starts; the `PrepStep` update with `snap_tol` follows at the same positions | `Activate` |
| Release | When nu . t exceeds `max_traction` (above zero); not tested for attachment in that update | `Update` |
| Cap | t is zero where nu . t exceeds `max_traction`: a node attached by `snap_tol` beyond max_traction / penalty has stiffness, no force, and is released next update | `LoadVector` |
| Failed step | Our reading, not run: rewound with the step's starting attachments | `FEStickySurface::Serialize` |
| Outputs | `contact gap`, `pressure`, `area` zero; `contact traction` filled | `FEStickySurface` |

**Built:** all of it, with the attachments on the device, one kernel for release and attachment as
`Update` is one loop, and activation at time zero or at the interface's step (`Term.activate`). A
missing `penalty` is 1. Tri3 secondaries are refused (E1).

**The attachment point depends on the iterates,** so round-off agreement needs FEBio's: the first
right-hand side takes a moving rigid body's increment linear in the rotation, d + theta x z
(`FieldTable.rigid_first_increments`; `FERigidSolver::RigidStiffnessSolid`). Another Newton strategy
changes the converged state ([deviations.md](deviations.md), rows 2 and 8e).

**Compared with FEBio 4.13.0** (`test_sticky.FebioAgreementTests`): `st_grasp_tri3`,
`st_grasp_quad4`, `st_block_on_slab`, `st_block_released`, `st_block_reattached`,
`st_block_snap_in_step`, `st_grasp_in_step`, and suite `co42` with its rigid body's free components
held (`co42_held.json`; needs `FEBIO_TEST_SUITE`). **Not compared:** a retry with nodes attached
(tested on the term), release under BFGS beyond `co42`, the special cases but the interior edge
(`ti_ridge`), a deformable tri3 primary, `sh30` and `sh31`. Two deliberate corners: row 8f of
[deviations.md](deviations.md).

## Sticky contact by augmented Lagrangian

`StickyAugmented`, `tests/test_sticky_auglag.py`; `laugon` AUGLAG (or 1).

**What FEBio does** (`FEStickyInterface` at develop `a2a2bdac`). A vector multiplier Lm per node,
zero at first; t = Lm + penalty g in force, cap and release, which zeroes Lm; the stiffness is the
penalty's. `Augment`: L0 = |Lm|, L1 = |Lm + penalty g| over all nodes; converged when |L1 - L0| / L1
(zero for L1 at most 1e-10) is below `tolerance`, never before `minaug`, always from `maxaug`; else
Lm += penalty g. Lm carries over time steps and is serialized.

**Built:** all of it; the penalty form runs the same kernels, and only AUGLAG joins the augmentation
loop (`Term.augment`), as FEBio augments only when an interface has AUGLAG (`FESolver::Augment`). Another `laugon` is refused, as FEBio's enum has none. **Compared with FEBio
develop** (`AgainstFEBio`): `sa_block_on_slab`, `sa_block_released`, `sa_grasp_quad4`, and the mini
clip `sa_mc_clip_c` with a retried step: iteration totals, every augmentation report
(`febio_dev/sa_reports.json`) and the logs. The published `tolerance` 1e-6 makes FEBio
develop stop, so the case uses 0.01.

## Tied contact, node on facet (penalty form)

`contact/tied.py`, `tests/test_tied.py`. A suture line, a stitch, a sewn-in patch.

**What FEBio does** (`FEBioMech/FETiedInterface.cpp`, `FETiedContactSurface.cpp` at `e4df3f8`):

| | FEBio | Where |
| --- | --- | --- |
| Activation | Once, at the interface's step: `sticky`'s projection; tied if `max_distance` is 0 or the distance is within it. No side or penalty test | `Activate` |
| `special` | 1 by default; 0 leaves a node that projects inside no facet at its nearest node untied | `HandleSpecialCases` |
| Gap | x - q - nu off, nu the facet's current normal, off half the shell thickness with `offset_shells` | `Update` |
| Force, stiffness | The anchored term's; with a shell offset the turning of nu is left out | `StiffnessMatrix` |
| Release | None; at penalty zero tied with no force | |
| `node_reloc` | With 1, a node's reference and current positions become q + nu off. **The elements do not follow**: solids keep the inverse reference Jacobian stored at initialization (`FESolidElement::m_J0i`) while `detJ0` and the output read the moved position | `ProjectSurface` |
| Outputs | `contact traction`; gap, pressure, area not overridden | `FETiedContactSurface` |

**Built:** all but `node_reloc` 1; tri3 secondaries (E1), augmented Lagrangian and Lagrange
multipliers are refused too. `node_reloc` 1 is refused: question 27 of [open_questions.md](open_questions.md).
In short, FEBio 4.13.0 on `ti_blocks` with `node_reloc` 1 gives the positions of the run without it to
1e-5, not those of a mesh with moved nodes at rest; following FEBio would take reference gradients
of one mesh and weights of another. No suite or lab input sets it. MJ decides once FEBio answers.

**Compared with FEBio 4.13.0** (`FebioAgreementTests`): suite `co26`; `ti_blocks`,
`_max_distance`, `_in_step`, `ti_ridge` (the interior-edge special case), `ti_ridge_not_special`,
`ti_shell_on_block`. **Not compared:** the outputs, a tri3 primary, a dynamic step.

## Sliding-elastic between two deformable bodies

`contact/sliding_pair.py`, `tests/test_sliding_pair.py`, `test_sliding_tri3.py`. The penalty form
where the secondary moves; `sliding_elastic.term` chooses this or the fixed target.

**What FEBio does** (`FEBioMech/FESlidingElasticInterface.cpp`, `FEContactInterface.cpp`,
`FECore/FENormalProjection.cpp`, `CompactSymmMatrix.cpp` at `e4df3f8`), per integration point r with
area factor J and normal nu:

| | FEBio | Where |
| --- | --- | --- |
| Projection | Every update. The facet stays while the ray along nu meets it; else the facet met at the smallest parameter above -`search_radius` | `FENormalProjection::Project` |
| Gap, release | g = nu . (r - q) + `offset`; released above `search_radius` or, unless `tension` 1, in tension | `ReleaseContactPoint` |
| Force | t = -(eps g) nu; H_k t J w on the primary, -H_l t J w on the secondary | `LoadVector` |
| Stiffness | The slip branch: not symmetric, not the force's derivative. The interface's `symmetric_stiffness` is unused | `StiffnessMatrix` |
| `auto_penalty` | eps = `penalty` E A / V per facet, E from the tangent at F = I **inverted as a 6 x 6 without the shear factors** and contracted with the normal: Young's modulus along an axis, less obliquely | `AutoPenalty`, `tens4ds::inverse` |
| Two passes | Surfaces exchanged, both added | |
| **Symmetric matrix** | A solver is "symmetric" by default and FEBio's format keeps one triangle, with MKL Pardiso row >= column: Newton factors L + L^T - D. The converged state is the same | `CompactSymmMatrix::Assemble` |

**Built:** all of it; the lower triangle mirrored in a symmetric step (`febio_symmetric_storage`);
tri3 facets with FE_TRI3G3 and `IntersectTri`. `auto_penalty` from the tangent of any material read (`_modulus_from_tangent`;
`Lee-Sacks` with `tangent_scale`, an uncoupled material as deviatoric tangent plus k I x I). FEBio's
oblique modulus is followed; a plain E A / V would leave suite `co41` visibly off FEBio.

**Compared** with FEBio 4.13.0 (`FebioAgreementTests`: `co41`, `co07`, `sh28`, `sd_blocks_one_pass`,
`_two_pass`, `_tension`) and develop `a2a2bdac` (tri3 in `test_sliding_tri3`; `ap_blocks_*` in
`test_clip_adjacent`). Round-off agreement needs FEBio's iterates and stored triangle.

**Different:** a new projection tries every facet, where FEBio walks an octree (row 8c of
[deviations.md](deviations.md)). With two passes FEBio adds the other surface's pressure to the
plot; here each pass has its own.

**Not built:** augmented Lagrangian, `seg_up`, `node_reloc`, shell bottoms (suite `co51`), friction or
`knmult` 1 on tri3, `auto_penalty` off hex8 or on a material not read, with history or with axes per
element. **Gradients:** refused: the stiffness is not the derivative, the facet is an event, the
release a kink.

## Tied-elastic contact

`contact/tied_elastic.py`, `tests/test_tied_elastic.py`: surfaces held at their separation at
activation.

**What FEBio does** (`FEBioMech/FETiedElasticInterface.cpp`, `FECore/FENormalProjection.cpp` at
`e4df3f8`). Once, at the interface's step: of the facets the ray along nu meets at a parameter of
absolute value below `search_radius`, the smallest; facet, (r, s) and G = q - r kept
(`InitialProjection`, `Project2`). Gap dg = q - r - G; t = eps dg, applied as in `sliding-elastic`.
Stiffness eps J w N N^T (x) I plus a part for the change of J: exact with `symmetric_stiffness` 0;
with 1, the default here, that part symmetrized. No release; two passes; `knmult` declared, unused.

**Built:** all of it, both stiffness forms, the lower triangle mirrored in a symmetric step; record
`facet`, `where`, `gap` per point, first pass first. **Different:** every facet is tried where FEBio
walks an octree; the lower index wins a tie. **Compared with FEBio 4.13.0**
(`FebioAgreementTests`): `te_blocks`, `te_blocks_two_pass`, `te_blocks_stored` (the stored triangle
sets the iterations, in FEBio as here), `te_blocks_in_step`. **Not built:** augmented Lagrangian, `auto_penalty`, facets but quad4.
**Gradients:** refused (not in `HISTORY_HELD`); with `symmetric_stiffness` 0 it is exact and needs
only its record held.

## FEBio's closest point projection

`contact/closest_point.py`, `tests/test_closest_point.py`. Read at `e4df3f8`:
`FECore/FEClosestPointProjection.cpp`, `FECore/FESurface.cpp` (`project2tri`, `project2quad`,
`ProjectToSurface`, `IsInsideElement`); develop `efd9b7f` is the same.

- **On a facet.** tri3: x dropped on the plane, H = (1 - r - s, r, s). quad4: Newton for the nearest
  point of the bilinear patch from a given (r, s), at most 51 increments, converged when the squared
  increment is below 1e-10, that increment not applied; else a walk from the centroid.
- **The search** (`Project`, special cases on):
  1. The nearest surface node, by a loop, strict `<`. In the form for a model node, that node and
     surface nodes whose facets contain it are skipped, and a `search_radius` above 0 limits it.
  2. x projected on each active facet at it from (0, 0); of those inside within the tolerance, the
     nearest.
  3. Else (`ProjectSpecial`) the facets at those facets' nodes, if nearer than the nearest node.
  4. Else an interior edge at the nearest node, met between its ends.
  5. Else, unless the node is on a boundary edge, the first facet at it, q the node, (r, s) (0, 0).

**Built** as read, for both forms. The point form is used with radius 0 only: FEBio's `Project(x)`
compares a squared distance with an unsquared radius. Never differentiated.

## Edge-to-surface sliding contact (FEBio's form)

`contact/edge_to_surface_sliding.py`, `tests/test_edge_to_surface_sliding.py`. FEBio's
`FEEdgeToSurfaceSlidingContact`: edge nodes pressed onto facets by a penalty on the normal gap. By
default the type runs as FEBio's class; `edge_contact="closest"` runs it as this code's form (F1).

### What FEBio does

Read at `e4df3f8`: `FEBioMech/FEEdgeToSurfaceSlidingContact.cpp`, the projection above,
`FECore/FEModel.cpp`, `FE_LINE2NI`; develop `efd9b7f` is the same.

**Data.** A surface constraint: an edge (line2, nodal integration) and a surface. Per node a facet
pointer, (r, s), normal, gap, and multipliers nothing changes. Defaults: `tolerance` 0.1, `penalty`
1, `minaug` 0, `maxaug` 0, `search_tol` 0.01, `seg_up` 0, `search_radius` 0.

**Updates** come after the surface pairs, at time-step preparation and every update of an iteration,
line search included; not before the interface's step. Facets may change in the first update, with
`seg_up` 0, or while the iteration is at most `seg_up`. A kept facet is projected on (a quad4 from
the kept (r, s)); outside by more than `search_tol`, the surface is searched from (0, 0), in the node
form with `search_tol` as tolerance. A failed search frees the node. The normal is
normalize(y_r x y_s) at (r, s); g = -n . (x - q), positive behind. No radius, no thickness. With
`search_radius` 0 a node behind a facet is paired at any distance.

**Force** (`ContactNodalForce`), per segment and node with a facet, in FEBio's residual:

    t  = max(0, penalty * g)                                  (m_Lm is 0)
    W  = J w = half the current length of the segment         (w = 1)
    on the edge node          + W t n
    on node l of the facet    - W t H_l(r, s) n

**Stiffness** (`ContactNodalStiffness`), W times the node-on-facet matrix. With N = (n; -H_l n),
T_a = (tau_a; -H_l tau_a), N_a = (0; -H_l,a n), tau_a the tangents, M the metric, K the curvature
n . y,ab, A = M + g K:

    D_1 = [A_22 (T_1 + g N_1) - A_12 (T_2 + g N_2)] / det A
    D_2 = [A_11 (T_2 + g N_2) - A_12 (T_1 + g N_1)] / det A
    Nb_1 = N_1 - K_12 D_2,   Nb_2 = N_2 - K_12 D_1

    k = t [ g (M^-1)_ab Nb_a Nb_b  -  D_a N_a  -  N_a D_a  +  K_12 (D_1 D_2 + D_2 D_1) ]
        + penalty * step(penalty * g) N N,          step(x) = 1 for x >= 0

Symmetric; on tri3 D_a N_a remain, on quad4 the twist K_12 enters. W is held, so it is the force's
derivative at fixed lengths (`TestStiffness`). At g = 0 the penalty part is there without force.

**Not done.** No `Augment`. Nothing at activation: the first projection is at `PrepStep`, before the
prescribed increments, whose product with this stiffness enters the first right-hand side. **A
failed time step:** the dump has gap, multipliers, normal and (r, s), not the facet pointer, so a
retry has the converged (r, s) on the failed attempt's facet. Search step 5 keeps q at the node and
(r, s) at (0, 0), so the normal and H_l are those of that point.

### Checked against FEBio

FEBio 4.13.0, the MKL Pardiso build; tolerances in the tests.

- **E1, E2** (`TestAgainstFEBio`): a truss segment through a tri3 and a warped quad4, and back. E1
  reaches g = 0 at a time step: the penalty part enters the first right-hand side
  (`apply_own_tangent`).
- **E3 to E6** (`TestPlate`): a beam on tri3 and quad4 plates, static and dynamic; slid over a ridge
  (`search_tol` 0.3, 0.01); E1 with `search_radius` 0.3.
- **The ridge.** Over E5's ridge both facets give one edge point and the first strictly nearer is
  kept: a tie rounding decides, and FEBio takes the other. E5 is compared to FEBio's digits up to it.
- **A failed time step** (`TestRetries`): E7, 27 retries. With the facet kept (decision E2) and the beam's
  points as FEBio keeps them ([deviations.md](deviations.md), row 8l), E7 is FEBio's run to the end;
  restoring the facet parts from FEBio ([finding](../../findings/2026-12-06_edge-contact-retry-facet.md)).
  Whether FEBio means to keep that facet is not known; it is followed.
- **An open end** (`TestOpenEnd`): a node past a tube's end is still paired through the interior-edge
  step. Recorded, not worked around.
- **In a step** (`TestInSteps`): E8, E9, a crimped ring let out by a tube. At a prescribed component
  FEBio's reaction includes the force (`FEResidualVector::Assemble`); so does the term's
  (`counts_in_reaction`), once a time step has begun. `seg_up` 1 and 3: `es_beam_slid_seg_up_*`.

### What is built, and the decisions

`EdgeToSurfaceSliding` keeps per node facet, (r, s), normal and gap, now and converged; a retry
keeps the failed attempt's facet (decision E2). The record holds the facet too, since a restart has no failed
attempt. `seg_up` reads `State.newton_iteration`, FEBio's `m_niter`. `fric_coeff` is FEBio-Warp only
(A25). Refused: edges but line2, facets but tri3 and quad4, nodes on a rigid body with unknowns,
forward sensitivities; `tolerance`, `minaug`, `maxaug` are reported without effect.

The run choice `contact_pattern` (`contact/pattern.py`) sets the block pattern of this interface
and its closest-point form. `"pairs"`, the default, has the blocks of the pairs in hand;
`"neighbours"` adds zero blocks over the facets around a pressing point's facet and leaves out
those of points more than a mean facet edge clear, so `"cudss-lazy"` keeps its analysis; `"near"`
takes them around every nearer point, outside the matrix and only at a new analysis. The matrix, run
and gradient are the same (`test_contact_pattern`).

### Gradients (stage E-G)

Through the adjoint with each node's facet and (r, s) read from a kept State's record
(`HISTORY_HELD`); `penalty` is a parameter. The adjoint needs the derivative, so `linearize(..., exact=True)` adds the change of W, W_i = sum of |x_b - x_a| / 2 over
the segments at node i (`_weight_stiffness`, `TestExactTangent`). A parameter of a prescribed
condition reaches the free components through lambda . dR/du; the force kernel reads work arrays the
tape does not follow, so the term records its own reverse step, u.grad -= K^T R.grad
(`_record_displacement_gradient`).

`TestGradients`: E1 and E2 with the upper wire node free, static and dynamic. On the quad4,
differences of the equilibrium are off by FEBio's projection tolerance (a small change moves the
closest point less than the unapplied increment), so the run's differences are used. Not covered: a node leaving its facet or crossing g = 0, the
wire's reference positions, `solve_on_tape`.

## Friction

`contact/sliding_friction.py` in `SlidingElasticPair`; `tests/test_sliding_pair.py`. `fric_coeff`,
`slip_tol`, and `knmult`, which FEBio sets to 1 with friction.

**What FEBio does** (`FESlidingElasticInterface::ContactTraction`, `SlipTangent`,
`StiffnessMatrix`, `PrepStep` at `e4df3f8`):

| | FEBio | Where |
| --- | --- | --- |
| Anchor | Each time step every point takes its facet and coordinates after the solver's `PrepStep` has projected anew, so **a sticking point is held where the last step ended**, not where it first stuck | `InitSlidingSurface` |
| Trial | t = eps (q_p - r - offset nu), the whole vector to the anchor | `ContactTraction` |
| Stick | Compressive, shear below `fric_coeff` times normal: t, the point set back to the anchor | |
| Slip | t = -p (nu + `fric_coeff` s), s the slip direction over sqrt(length^2 + (`slip_tol` sqrt(J))^2) | `SlipTangent` |
| First contact | Slips | |
| Stiffness | Stick: the anchored term's with an area part; slip: the full expression with `knmult` terms. Not symmetric | `StiffnessMatrix` |
| `tension` | FEBio stops | `Init` |

**Built:** one kernel, FEBio's two branches transcribed, `knmult` 1 also without friction. The
anchor rule shows on suite `co47`: keeping the first anchor parts in its third step. Stick or slip
is chosen per residual, so round-off agreement needs FEBio's iterates (row 8e). **Compared with FEBio
4.13.0:** `co47`, `co34`, `sd_blocks_friction`, `_friction_two_pass`, `sd_blocks_knmult`. **Not
built:** augmented Lagrangian (`co44`, `co48`), `stick status`. **Gradients:** refused.

## Decision points

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| N1 | Self-contact pair multiplicity | FEBio's in a run (2, or 0 to 2 with gates); 1 on its own | Our reading; `SelfContactCountTests` | Steve |
| N2 | `kc` with several pair classes | **Open, not asked:** (a) a wire radius in `R_in`, which makes wire on wire far softer, since the force at `R_in` goes as `R_in^-5` for `p = 4`; (b) a radius per point with common `R_in`, `R_out`; `kc` given, or per class from a target force at a target gap through `2 pi g phi(g)` | `kc` has other units per class (area by area, length by area, length by length) | Steve, the group |
| N3 | Integration weights | Reference by default; current with `"febio-4.13"` | Exact derivatives; FEBio's since `95d1998a` | Steve, Warp team |
| N4 | `w_tol`, `R0_min` gates | Per element pair in a run; per point pair on its own | [contact_in_run.md](contact_in_run.md#7-decision-points) K3 | Steve |
| N5 | Residual sign | FEBio's in a run; the lone term keeps internal plus contact | K1 there | Steve |
| N6 | Newton's tangent | The full pair Hessian; the projected one not yet a fallback | Exact | Steve |
| N7 | Precision | FP64 | [materials.md](materials.md) T11 | Warp team |
| E1 | Tri3 secondaries of `sticky`, `tied` | Refused | Not compared | |
| E2 | Edge facet after a failed step | The failed attempt's; the rest restored | FEBio's dump | MJ |
| E4 | The nearest node | A loop over all nodes | Exact; no size needs more | |
| F1 | What runs FEBio's edge-to-surface sliding contact | FEBio's class; this code's form with `edge_contact="closest"` | FEBio's stalls in a valley between facets (A22) | |

## Rules the solver must apply

* The smooth form refines facets longer than `2 R_out` to a spacing of `R_out`; `R_out / 2` is
  advised, not applied.
* With the smooth form a step moving a node beyond `R_out` is cut; with FEBio's law the line search
  decides unless `contact_step_limit="R_out"` ([deviations.md](deviations.md), row 6).
* Self-contact exclusion by topology plus reference distance, never the distance alone; FEBio's
  `exclude_neighbors` 1 is the default `from_febio_block` applies.

## What differentiates, and what does not

The potential (`DifferentiabilityTests`): with reference weights, energy, force and tangent are
exact derivatives of one another; with current weights the force is not the energy's gradient. `kc` per class has gradients
(`residual_parameter_vjp`). Not differentiated: the pair list, `R_in`, `R_out`, `p`, the radii.
`energy_and_gradient(state)` returns the tape gradient on the device; Hessian products come from
`linearize().apply`. With `w_tol = 0` the energy is C2.

## Not yet implemented

`check_intersections`; augmented Lagrangian of the tied interfaces and the deformable sliding pair;
`tied-facet-on-facet`; `node_reloc` 1; tri3 secondaries of the node-on-facet interfaces; a hierarchy
for projecting onto a moving surface; FP32 kernels.

## Standing measurements

| Quantity | Value | Input, device, versions | Commit |
| --- | --- | --- | --- |
| Pattern changes of a sliding pair; cuDSS analyses for 182 factorizations | 263 of 349 updates; 174 (`"cudss"`), 120 (`"cudss-padded"`), all runs 16 to 17 s; `"direct"` on four CPU threads 64 s; FEBio 4.13.0 with MKL Pardiso 11 s | Suite `co07`, Tesla P100, cuDSS 0.8.0.10 | not recorded |

## Run

`FebioDiagnosticTests` in `test_contact_potential` is FEBio's `FEBioTest/FEContactDiagnostic.cpp` check.

```bash
uv run tools/run_tests.py --tier quick --domain contact
```

## References

* Kamensky D, Xu F, Lee C-H, Yan J, Bazilevs Y, Hsu M-C. A contact formulation based on a volumetric potential: Application to isogeometric simulations of atrioventricular valves. Comput Methods Appl Mech Eng 2018;330:522-546. doi:10.1016/j.cma.2017.11.007
* Wu W, Ching S, Maas SA, Lasso A, Sabin P, Weiss JA, Jolley MA. A computational framework for atrioventricular valve modeling using open-source software. J Biomech Eng 2022;144(10):101012. doi:10.1115/1.4054485
* Aslan S, Mangine NR, Laurence DW, Sabin PM, Wu W, Herz C, Unger JS, Maas SA, Gillespie MJ, Weiss JA, Jolley MA. Simulation of transcatheter therapies for atrioventricular valve regurgitation in an open-source finite element simulation framework. Ann Biomed Eng 2026. doi:10.1007/s10439-025-03959-w
* Maas SA, Ellis BJ, Ateshian GA, Weiss JA. FEBio: Finite elements for biomechanics. J Biomech Eng 2012;134(1):011005. doi:10.1115/1.4005694
