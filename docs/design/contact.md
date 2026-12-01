# Contact

Point-based contact for valve leaflets and self-expanding devices: an initial
exploration, built on Kamensky et al. (2018) and FEBio's `FEContactPotential`.
This page is the code map and the list of what is and is not equivalent to FEBio.

**Layout.** This note follows the layout of the design set: a flow diagram, what has been explored, and decision points with options and a proposal ("Initial explorations" and "Decision points" below). The [design overview](overview.md) shows where it sits, [remaining areas](remaining_areas.md) lists every decision by reviewer, and the [work plan](work_plan.md) says what depends on it.

## At a glance

The pieces of the module and how they connect to the rest of FEBio-Warp.

```mermaid
flowchart TB
    quad["Quad4 and Tri3 facets<br/>leaflets, vessel,<br/>device surface"] --> points
    seg["2-node segments<br/>chordae,<br/>beam centerlines"] --> points
    nodes["Nodes as points"] --> points
    points["<b>ContactPoints</b><br/>node-weighted points: weight, area,<br/>radius, body, source element"]
    block(["FEBio contact<br/>potential block"]) --> params["<b>PotentialParams</b><br/>kc, p, R_in, R_out,<br/>scale per pair class<br/>from_febio_block"]
    points --> search["<b>PairSearch</b><br/>wp.HashGrid, count and fill<br/>on the device<br/>exclusions, R0_min, w_tol,<br/>pair classes"]
    search --> pot["<b>ContactPotential</b><br/>pair energy, force,<br/>Hessian blocks<br/>full or PSD-projected"]
    params --> pot
    pot --> term["<b>ContactPotentialTerm</b> on its own,<br/><b>ContactPotentialInRun</b><br/>as a term of a run<br/>residual, tangent, results"]
    term --> solver["Newton solve<br/>with domains and loads"]
    term --> metrics["Contact area, pairs, energy;<br/>smooth measures for objectives;<br/>count of intersecting facet pairs"]
    term -.-> grad["Gradients<br/>wp.Tape, parameter adjoint,<br/>energy_and_gradient for PyTorch and JAX"]
    iface["ContactInterface, ContactSet<br/>seam for sliding, sticky, tied"] -.- term
```

One Newton iteration with contact, and what the adjoint reuses.

```mermaid
flowchart TB
    x(["Current positions"]) --> upd["Update point positions<br/>and, in current weight mode,<br/>weights"]
    upd --> pairs["build_pairs<br/>hash grid, exclusions, gates<br/><i>smooth form in a run:<br/>list kept with a margin</i>"]
    pairs --> force["Pair energy and force<br/>scattered to nodes through<br/>the point weights"]
    force --> hess["Pair Hessian blocks<br/>full tangent first"]
    hess --> tang["ContactTangent<br/>matrix-free action or hessian_bsr"]
    tang --> over{"check_overflow<br/>the only host read"}
    over -- list incomplete --> grow["Rebuild the<br/>pair list"] --> pairs
    over -- complete --> solve["Linear solve with the other terms"]
    solve --> desc{"Solver rule:<br/>descent direction ?"}
    desc -- no --> proj["Use the<br/>PSD-projected tangent<br/><i>not yet a rule<br/>of the run</i>"] --> solve
    desc -- yes --> guard{"Solver rule:<br/>no nodal move<br/>above R_out<br/><i>(a crossing is counted,<br/>not yet acted on)</i>"}
    guard -- no --> cutstep["Cut the step"]
    guard -- yes --> conv{"Converged ?"}
    conv -- no --> x
    conv -- yes --> adj["Converged state:<br/>pairs frozen<br/>for the adjoint"]
```

## What is implemented

| File | Content |
|---|---|
| `contact/points.py` | `ContactPoints`: node-weighted points with integration weight, area, radius offset, body, source element, and the derivative weights that give current normals and current Jacobians. Builders for Quad4 facets (`quad_facet_points`: FEBio default 2x2 Gauss, `higher-order` 4x4, or a regular sub-lattice; `quad_facet_points_by_size`, added November 28: a sub-lattice only on the facets that are large against a spacing limit), Tri3 facets (`tri_facet_points`: 1, 3 or 7 points), 2-node segments for chordae and beam centerlines (`segment_points`, by spacing or count), nodes as points (`node_points`), and `boundary_triangles` for a Tet4 surface. |
| `contact/search.py` | `PairSearch`: float64 `wp.HashGrid` on the points, count-and-fill pair list with a device-side scan, fixed-capacity buffer with a single host overflow check. Exclusion by body, reference distance (`R0_min`), shared node (`exclude_neighbors`, FEBio's default) or same element only, and `w_tol`. Pair classes from an `[n_bodies, n_bodies]` table. |
| `contact/potential.py` | The Kamensky volume potential as FEBio implements it (`FEContactPotential`): `PotentialParams` (per-class `kc`, `p`, `R_in`, `R_out`, pair multiplicity `scale`), nondimensional force law, pair energy/force kernel, pair Hessian blocks (full or PSD-projected), matrix-free tangent action chained through the point weights, device BSR assembly (`hessian_bsr`, warp.sparse), host triplets and dense for tests, minimum effective distance for the `r_min` guard, reference or current (FEBio) integration weights, Wu 2022 contact area and Zelonis 2026 contact fraction. `from_febio_block` translates a FEBio `contact potential` block, FEBio names unchanged. |
| `contact/enforcement.py` | `ContactPotentialTerm`: the potential behind `contracts.PhysicsTerm` with the residual sign convention (internal + contact - external), a `ContactTangent` operator (apply, apply_transpose, assemble), results, and `energy_and_gradient` as the building block for PyTorch and JAX custom ops. |
| `contact/interface.py` | `ContactInterface` protocol and `ContactInterfaceBase`, the FEBio-style seam for further laws (sliding with friction, sticky, tied); `ContactSet` drives several interfaces as one. |
| `contact/in_run.py` | Added November 28. `ContactPotentialInRun`: the potential as a term of a run, with FEBio's residual sign, points from the model's surfaces, and its tangent in a matrix of its own; FEBio's form and a smooth form of the law. See [contact in a run](contact_in_run.md). |
| `contact/objectives.py` | Added November 28. Smooth measures of contact for objectives: contact energy, contact force, a soft contact area, with gradients. |
| `contact/intersections.py` | Added November 28. A count of intersecting facet pairs per state, with an exact test. |
| `contact/sliding_elastic.py` | Added November 28. `SlidingElastic`: FEBio's `sliding-elastic` interface with the tension flag, penalty only and without friction, against a fixed rigid surface, as a term of a run. See [shape enforcement](shape_enforcement.md). |
| `contact/sticky.py` | Added November 29. `Sticky`: FEBio's `sticky` interface in its penalty form, as a term of a run: a node of the primary surface that crosses the secondary surface is attached to the point it meets and held there. Attach on crossing or within `snap_tol`, release above `max_traction`; `gap_offset`, `flip_secondary`, a penalty on a load curve; a tri3 or quad4 primary, also on a rigid body the input moves, and a quad4 secondary. See [Sticky contact](#sticky-contact-penalty-form) below. |
| `tests/test_contact_potential.py` | Law continuity; force against finite differences of the energy and tangent action against finite differences of the force, in the blend region, in the stiff core, and with radius offsets; assembled symmetry; PSD projection; tape gradient in both weight modes; parameter adjoint against finite differences; exclusion rules; guards for coincident and overlapping points; pair classes; current weights; pair multiplicity; BSR against the matrix-free action; FEBio block translation; FEBio's contact diagnostic check; metrics. FP64. Run on CPU and on a GPU: `FEBIO_WARP_TEST_DEVICE=cuda:0` runs the same checks on a GPU, and one graph-capture test runs only there. |
| `tests/test_contact_from_model.py`, `tests/test_contact_in_run.py`, `tests/test_contact_objectives.py`, `tests/test_contact_intersections.py`, `tests/test_sliding_elastic.py` | The tests of the files added November 28: a FEBio record to contact parameters, contact in a run against FEBio, the smooth measures, the intersection test, and the sliding-elastic interface. `tests/test_sticky.py`: the sticky interface against FEBio on four small cases, its forces, stiffness and attachment state. |
| `examples/contact/point_spacing.py` | The lattice sums behind the point-spacing rule. |

FEBio's own test suite (`FEBioTest/` on the develop branch) is the reference
for further checks. `FebioDiagnosticTests` applies the check of
`FEContactDiagnostic.cpp` (its two-hex geometry, its two surfaces, contact
stiffness against a finite-difference derivative of the contact residual, pass
below 1e-3 percent) to the contact potential; FEBio's diagnostic itself
exercises a sliding interface. The tangent diagnostics there are the model for
element and material checks as those components arrive.

## Conventions

* Distances are evaluated as `|x_j - x_i| - radius_i - radius_j`. With zero radii
  the law is FEBio's. A wire on its centerline with `radius = r_w` is a capsule;
  for a FEBio-equivalent run set the radius to zero and put `r_w` into `R_in`,
  which is what FEBio's edge-to-surface contact potential requires.
* `weight` is the reference-facet Jacobian times the rule weight (area) for
  surfaces and segment length times rule weight for lines. `weight_mode="current"`
  switches to current Jacobians as FEBio does (`UpdateSurface`); FEBio does not
  differentiate the weights and neither does this module in that mode, so the
  force is then not the exact energy gradient. The tape and finite-difference
  tests apply to the reference mode. `kc` is unscaled, as in FEBio, so it
  carries the units that make `weight_i * weight_j * kc / r^p` a force.
* Inside the kernels distances are `s = r / R_out`, so one set of coefficients
  serves models in millimetres and in metres. The package computes in the
  units of the input file, as FEBio does.
* Pair selection and pair evaluation are separate steps. `build_pairs` (or
  `update_pairs` on the term) is called once per Newton iteration in a forward
  solve and once at the converged state for a frozen-pairing adjoint.
* Nothing between `build_pairs(sync=False)` and `check_overflow()` touches the
  host. Pair search, energy, force and pair Hessian blocks are meant to be
  captured in a CUDA graph (`test_newton_body_is_graph_capturable`, GPU only);
  `hessian_bsr` has not yet been exercised under capture. If `check_overflow`
  returns True the list was incomplete and must be rebuilt.

## FEBio equivalence: what the source says

Taken from `FEBioMech/FEContactPotential.cpp` and
`FEEdgeToSurfaceContactPotential.cpp` on the develop branch, not from the papers.

* Contact points are facet Gauss points (2x2 per quad, 3 per triangle by default;
  16 and 7 with `integration_rule="higher-order"`); the edge-to-surface variant
  uses nodal integration on 2-node line elements (FE_LINE2NI: a point at each
  node, weight 1), and on the facets of its surface too (FE_QUAD4NI, FE_TRI3NI:
  the surface of a surface constraint is built with nodal integration,
  `FESurfaceConstraint::UseNodalIntegration`; seen against a FEBio run, where
  Gauss points on the facets were off by a quarter). Weights are current Jacobian times rule weight on each side.
  `kc` is unscaled. The grid cell size is at least `R_out`; pairs are activated
  per element pair; the tangent is the full pair Hessian.
* By default element pairs that share a node are skipped (`exclude_neighbors`
  is 1 unless the input sets it; before FEBio 4.12 it was always so). With
  `exclude_neighbors` 0 only an element against itself is skipped. `R0_min` (reference distance)
  and `w_tol` (cosine between the pair direction and the primary point's current
  facet normal) are element-pair activation gates: one Gauss-point pair that
  passes activates the whole element pair, which is then summed without
  rechecking. `check_intersections` runs an edge-facet test and cuts the step.
* **Where this module differs.** Used on its own, without the tables of
  which point belongs to which facet, `R0_min` and `w_tol` are applied per
  point pair, and `w_tol` passes if either point's normal passes. In a run
  with FEBio's form of the law they are FEBio's tests of an element pair,
  by the normal of the primary element (`flag_pairs_by_element` of
  `contact/search.py`, built November 30, 2026: the list holds every point
  pair in range and each carries the number of times FEBio sums it, 0 to 2). FEBio's edge-to-surface variant declares `w_tol` but does not use it;
  here it acts through the surface point's normal. `check_intersections` is not
  implemented (a count of facet crossings is, in `contact/intersections.py`).
* **Pair multiplicity (for Steve's review).** `Update` activates element pairs
  from every primary element, and `LoadVector`/`ElementForce` and
  `StiffnessMatrix`/`ElementStiffness` add each activated pair to both
  elements. When one surface is both primary and secondary (the open
  mitral input uses `ContactLeaflet` for both), the pair (A, B) appears to be
  activated from A and again from B, so every self-contact pair would enter
  twice relative to the unordered sum here. `PotentialParams(scale=2)`
  reproduces that; `from_febio_block(..., scale=2)` is the switch. Whether
  this reading is right, and if so whether it is intended, is a question for
  the FEBio team.

## Sticky contact (penalty form)

Added November 29, 2026: `contact/sticky.py`, `tests/test_sticky.py`. FEBio's `sticky` interface in its penalty form: a node attaches when it crosses the secondary surface, or comes within `snap_tol` of it, and is released above `max_traction`. Release and `snap_tol` were added on November 30, with the boundary condition `rigid` that the suite's peel input needs ([constraints.md](constraints.md)). The published mitral clip repairs use it with both at zero ([valve_workflow.md](valve_workflow.md), sections 4 to 4.2). Its augmented Lagrangian form is refused by the coverage report with the reason.

**What FEBio does** (`FEBioMech/FEStickyInterface.cpp`, `FECore/FEClosestPointProjection.cpp`, `FECore/FESurface.cpp` at `e4df3f8`). Node on facet: the points are the nodes of the primary surface.

| | FEBio | Where |
| --- | --- | --- |
| When | `Update` runs in every update of the model (`FEModel::Update`): at the start of a time step, before the first residual, with the positions of the last converged state and the parameters of the new time (`FESolidSolver2::PrepStep`); after every Newton iterate and every trial of the line search; after a rewind | `FEStickyInterface::Update` |
| The point | The node's position moved by `gap_offset` along its nodal normal. The normal is that of the primary surface: the normalized sum, over the facets at the node, of (y_next - y) x (y_prev - y). It is computed once, when the surface is initialized, and the interface never computes it again: **the offset does not turn with a primary that rotates**. Confirmed by a run: the grasp cases below agree with FEBio to 6e-13 with the reference normal while the arm turns by 30 degrees | `FESurface::Init`, `UpdateNodeNormals` |
| Projection | Only for a node that is not attached, and only while the penalty is not zero. The secondary node nearest to the point is found over the whole surface (**no search radius**). The point is projected on each facet at that node (a quad4: Newton iterations for the nearest point of the bilinear patch, with a walk from the facet's centroid if they fail); of those whose projection lies inside within `search_tolerance`, in facet coordinates, the nearest is taken. If there is none: the facets at the nodes of those facets, if the projection is nearer than the nearest node; then the projection on an interior edge at the nearest node; then the nearest node itself, unless it is on the boundary of the surface | `FEClosestPointProjection::Project`, `ProjectSpecial`; `FESurface::ProjectToSurface`, `project2quad` |
| Attachment | With q the projection and nu the normal of the facet there: the node attaches if nu . (q - x) > -`snap_tol`, that is, once the point is behind the surface. The facet and the facet coordinates (r, s) are kept from then on | `Update` |
| `flip_secondary` | Reverses nu in that test (and in the `max_traction` test). The facets are not inverted and the projection is the same. A node is "behind" the surface on the side its normal points away from, so a primary that comes from the side the normals point away from needs the flag: without it every node attaches at once, however far away | `Update` |
| Gap | Of an attached node, the vector g = x - q(r, s), with q the point of the kept facet at the kept coordinates in the current configuration. The whole vector, not its normal part | `Update` |
| Force | t = penalty g. On the node -A t, on node l of the facet +A H_l(r, s) t, with A the reference area of the primary surface that belongs to the node: the facets are integrated at their nodes (a tri3: a third of its area to each node; a quad4: the Jacobian at the corner). The penalty is a stiffness per area, and the result depends on the mesh of the primary | `LoadVector` |
| Stiffness | A penalty N N^T (x) I with N = (1, -H_0, ..., -H_3). The exact derivative of the force with the attachment held, symmetric | `StiffnessMatrix` |
| The penalty | May be on a load curve, and is also the switch: at zero nothing attaches and no force acts | `Update`, `ProjectSurface` |
| Activation | `ProjectSurface`: every attachment is cleared and the test above is made once, without `snap_tol`, if the penalty is not zero then. For an interface declared in a step, when the step starts, at the state the step before ended in and with the penalty of that time. The update of `PrepStep` (first row) follows before the first residual, so the test with `snap_tol` is made at those same positions | `Activate`; `FESolidSolver2::PrepStep` |
| A failed time step | Our reading of the source, not confirmed by a run: the model is rewound to the state the step started from, attachments included | `FEAnalysis::Solve`; `FEStickySurface::Serialize` |
| Release | With `max_traction` above zero, an attached node is released in an update when nu . t exceeds it, with nu the normal of its facet at its kept coordinates then. A node released in an update is not tested for attachment in that update; from the next it is, like any other, so with `snap_tol` above `max_traction` / penalty it attaches again at once | `Update` |
| Cap of the force | `LoadVector` sets t to zero where nu . t exceeds `max_traction`. `Update` runs before every residual and has released every attached node above the limit, so the cap acts on a node that attached in that update by `snap_tol`, farther from the surface than `max_traction` / penalty: it is attached and has its stiffness (`StiffnessMatrix` has no cap) but no force in that residual, and the next update releases it. A node in that band attaches and is released in turn from one update to the next | `LoadVector` |
| Outputs | `contact gap`, `contact pressure` and `contact area` are zero on the surfaces of a sticky interface whatever it does; `contact traction` is the variable it fills | `FEStickySurface` |

**What is built.** One term per interface (`Sticky`), with the attachment state on the device: per primary node the kept facet (-1 while free) and its two facet coordinates. The release and attachment tests are one kernel over the primary nodes, as FEBio's `Update` is one loop, with FEBio's projection and its special cases written out; the first update of the term is the activation, without `snap_tol` and without release, made at time zero for an interface of the model and when its step starts for an interface declared in a step (`Term.activate`, called by `run`); the force has FEBio's cap; forces, stiffness and the product of the stiffness with a vector are kernels over the attached nodes. The state of the last converged step is kept beside the current one, and the first update at a new time starts from it, which is what FEBio's rewind does for a time step that is tried again. The stiffness is FEBio's, which is exact, so there is no second tangent. Its pattern follows the attachments, so it is a matrix of its own that the system adds before the solve, as for the contact potential ([contact_in_run.md](contact_in_run.md)). The outputs are FEBio's: zeros for gap, pressure and area, and the nodal traction in the term's results.

A primary on a rigid body that the input moves ([constraints.md](constraints.md)) needs nothing special: its nodes are prescribed, so their rows are masked and the forces act on the secondary only.

**The attachment point depends on the path of the iterations.** A node attaches in the update after an iterate, at the point of the secondary surface it projects on then, not at the converged state. Two runs that take different iterates therefore hold the tissue at slightly different points, and converge to different states. Two consequences:

- To agree with FEBio at round-off, FEBio's iterates are needed (releases are decided at iterates too). For that the first right-hand side of a time step takes the increment of the nodes of a moving rigid body as FEBio does, linear in the rotation increment, d + theta x z (`FieldTable.rigid_first_increments`; `FERigidSolver::RigidStiffnessSolid`), while the nodes move by the rotation itself. With the increment of the rotation itself in that term, the last four nodes of the grasp case attach 1e-4 of the patch size from FEBio's points and the stress differs by 1.6e-3. The generated cases ask for full Newton (`max_ups` 0); the suite's input asks for BFGS and is run with FEBio's strategy (`**FEBIO`).
- A run with another Newton strategy than FEBio's (`nonlinear="newton"`, full Newton where an input asks for BFGS or Broyden, [deviations.md](deviations.md), row 2; the default follows the input) attaches at the points its own iterates give. The difference is of the size of what one iterate moves the surfaces, and it is a difference in the converged result, not only in the path ([deviations.md](deviations.md), row 8e).

**Checked against FEBio 4.13.0** (`references/small_problems`, `tests/test_sticky.py`; CPU and a Quadro RTX 8000):

| Case | What it is | Displacement | Stress | Iterations |
| --- | --- | --- | --- | --- |
| `st_grasp_tri3` | A rigid tet4 arm with a tri3 face turns up by 30 degrees into a pinned 8 x 8 shell patch and back down by 18. 16 of 20 face nodes attach in time step 7 and 4 more in time step 16, while the arm pulls the patch below its plane. `gap_offset` 0.2, `flip_secondary` 1, penalty on a load curve | 6.4e-13 | 3.4e-12 | FEBio's in all 20 time steps |
| `st_grasp_quad4` | The same with a hex8 arm, a quad4 face, the patch surface written with reversed facets and `flip_secondary` 0 | 6.4e-13 | 3.0e-12 | FEBio's in all 20 |
| `st_block_on_slab` | An elastic hex8 block pushed into an elastic hex8 slab and pulled away again. The primary is a face of the block, so the forces on the primary nodes act (with a rigid primary they are masked), and the secondary is a face of solid elements. Nodes attach row by row; at the end they hold the block in tension | 8.3e-13 | 7.8e-13 | FEBio's in all 20 |
| `st_block_released` | The same block and slab with `max_traction` 0.2 and `snap_tol` 0.004. Each row attaches a time step earlier, within `snap_tol` and before it crosses, and on the way back the nodes come off: 9, 6, 4, 1 hold in the last four states | 8.3e-13 | 7.8e-13 | FEBio's in all 20 |
| `st_block_reattached` | The same with `snap_tol` 0.02, above `max_traction` / penalty (0.01), and a third stroke: every node comes off and attaches again when the block is pushed back. On the way in, nodes attach and are released in turn between updates, with the cap of the force acting; without the cap the first three time steps take 4, 3, 4 iterations where FEBio takes 5, 5, 4, and the state differs by 1e-2 | 8.3e-13 | 8.0e-13 | FEBio's in all 30 |
| `st_block_snap_in_step` | The block and the slab in two steps; the interface is declared in the second, with `snap_tol` 0.03, when the highest row is 0.02 short of the slab and about to move away. FEBio's order (activation, then the update of `PrepStep` with `snap_tol`, both where the step starts) attaches that row and holds it; tested first after the first increment, nothing would attach (a difference of 0.85 of the largest displacement) | 1.6e-12 | 3.2e-12 | FEBio's in all 20 |
| `st_grasp_in_step` | The interface declared in the second of two steps, after the arm has passed through the patch: all 20 nodes attach in the first update of step 2, up to 0.9 from the patch | 9.1e-13 | 2.9e-12 | FEBio's in 19 of 20 (4 against 5 in one) |

Largest difference over all states relative to the largest value; FEBio's log has 12 digits. With the offset left out the first case differs from FEBio by more than 1e-2, so the comparison does test the offset and its normal.

A missing `penalty` is 1, as in FEBio.

**The suite's inputs.** FEBio's suite has three sticky inputs, `co42`, `sh30` and `sh31`, all with `max_traction` 0.01 and `snap_tol` 0.01. In each, the body that pulls is rigid and free in two components (x, and the rotation about y), and this code reads rigid bodies that are fixed or moved by the input, so none runs as published. `sh30` also joins shells to solid elements and `sh31` has quadratic elements (hex20, quad8). `co42`, a strip of hex8 peeled off a rigid surface, needs nothing else, so it is run with those two components held: the strip is then lifted straight up and still comes off node by node. FEBio 4.13.0 was run on the same changed input (`references/febio_suite/held_reference.py`; the suite's input is not stored, FEBio's results are in `co42_held.json`).

| Case | What it is | Time steps | Iterations | Displacement |
| --- | --- | --- | --- | --- |
| `co42`, body held | 180 hex8, 388 nodes; 16 nodes tied to the rigid body, which the input lifts by 4. The 124 strip nodes within `snap_tol` attach in the first time step; all are off by step 15. BFGS as the input asks, automatic time stepping | FEBio's 29, at FEBio's times | FEBio's in every step (162) | Within 5e-12 of the largest at the five stored states where nodes hold or the strip hangs free; 1.6e-5 (CPU), 2.0e-6 (GPU) in the step where the last 12 nodes come off, which takes 32 iterations and leaves the strip held at one end only, found to FEBio's `dtol` of 1e-3 |

That the time steps and iterations are FEBio's in every step means the releases happen at the same iterates. The test needs a checkout of the suite (`FEBIO_TEST_SUITE`) and is skipped without it; `st_block_released` and `st_block_reattached` cover release and `snap_tol` without one, with full Newton.

**Known gaps: not compared with FEBio.** A time step that fails, or is cut back, and is tried again while nodes are attached: the attachments of the last converged state are restored, which is tested on the term alone, and no case makes FEBio rewind such a step. Release under BFGS is compared only on `co42`, which needs the suite checkout; the stored cases with release ask for full Newton. The special cases of the projection (a point that projects on no facet at its nearest node: the neighboring facets, an interior edge, the nearest node itself), as on a curved secondary, which the cases do not reach: their secondaries are flat when the nodes attach. A tri3 primary on a deformable body (tri3 is compared on a rigid arm, a deformable primary with quad4). `co42`, `sh30` and `sh31` as published, which wait for rigid bodies with unknowns. Two corners where this code differs from FEBio by intent are row 8f of [deviations.md](deviations.md).

**Not built.** Augmented Lagrangian; a tri3 secondary; a load curve on a setting other than the penalty (`max_traction`, `snap_tol`, `gap_offset`, `search_tolerance`, `flip_secondary`), refused with the reason since it would be read as a constant; a search structure for the nearest node (a loop over the secondary nodes on the device, for the primary nodes that are not attached, and only while the penalty is not zero).

**Gradients: not planned** (decided November 30). The adjoint refuses a system with the term, with the reason, so that a gradient through such a model fails where it would otherwise be wrong: the attachments are kept for the state being solved, not per stored state, and the reverse sweep would need them per state.

**For the FEBio team** ([deviations.md](deviations.md), section 5, questions 18 to 20): the offset normal that does not turn; a projection without a search radius; and the nearest node as the projection, which keeps facet coordinates (0, 0) with the node's position.

## Initial explorations

A summary of "What is implemented", in the form used across the design notes.

| Explored | Result |
| --- | --- |
| The potential as FEBio implements it: law, pair energy and force, pair Hessian | Force matches finite differences of the energy and the tangent action matches finite differences of the force |
| Pair search on the device with exclusion rules and gates | Implemented with `wp.HashGrid` in double precision |
| The tangent as an action and as an assembled block matrix | Agree |
| Gradients on the tape, and the parameter term an equilibrium adjoint needs | Match finite differences, with pairs held fixed |
| FEBio's contact diagnostic check applied to the potential | Passes |
| A FEBio `contact potential` block through `from_febio_block` | Translated with FEBio's names |
| Contact inside a run with domains, loads and a solver | Built since as a first template; results in the [contact in a run note](contact_in_run.md) |
| A comparison with a FEBio run | Done since: suite problem `co62`, two small cases and the closure of the open mitral input ([contact in a run](contact_in_run.md)) |
| A GPU run | All contact tests, with the CUDA graph capture test, pass on a GPU (November 27, a workstation with two Quadro RTX 8000 (Warp 1.19.0, driver 580.82.07)). No timing |

## Decision points

Each row points to where the detail is. IDs follow the scheme of the design set (N for the contact law; K is used for contact in a run).

| ID | Decision | Options | Proposed | For | Detail |
| --- | --- | --- | --- | --- | --- |
| N1 | Pair multiplicity in self-contact | FEBio appears to add each self-contact pair twice. (a) The unordered sum, `scale` 1. (b) `scale` 2, as FEBio appears to | Match FEBio once the reading is confirmed | Steve | "FEBio equivalence" above |
| N2 | How `kc` is specified with more than one pair class | (a) A wire radius absorbed into `R_in`, as FEBio's edge-to-surface potential. (b) A radius offset per point with common `R_in` and `R_out`. And `kc` as an input, or derived from a target force and gap | Not settled | Steve, the group | "Open question for review" below |
| N3 | Integration weights | (a) Current weights, as FEBio, where the force is not the gradient of the energy. (b) Reference weights, where energy, force and tangent are exact derivatives of one another | (a) for comparison with FEBio; (b), the default here, where exact derivatives matter. Which one a FEBio block selects is to settle | Steve, Warp team | "What differentiates" below |
| N4 | The `w_tol` and `R0_min` gates | Per element pair, as FEBio, or per point pair | Per element pair in a run with FEBio's form, built November 30, 2026. See decision K3 in the [contact in a run note](contact_in_run.md#7-decision-points) | Steve | |
| N5 | Residual sign | FEBio's, or the one documented here | See decision K1 in the same note | Steve | |
| N6 | The tangent Newton uses | (a) The full pair Hessian. (b) The projected one | (a) first, (b) as the fallback | Steve | "Rules the solver must apply" below |
| N7 | Precision | Double throughout, or single for queries and later for kernels | Double for now; see decision T11 in the [materials note](materials.md) | Warp team | "Not yet implemented" below |

For gradients: the pair list and the gates are selected in a separate step and never differentiated. `kc` per class receives gradients; `R_in`, `R_out`, `p` and the radius offsets are fixed model data.

In the [work plan](work_plan.md) contact in a run is package W5, verified first on the FEBio test suite problem `co62`.

## Open question for review (Steve Maas and all)

How `kc` should be specified with more than one pair class. With the force and
its slope continuous at `R_in`, the force at the core boundary is
`p kc (R_out - R_in) / (2 R_in^(p+1))`: at fixed `kc` the stiffness scales as
`R_in^-5` for `p = 4`. Absorbing a wire radius into `R_in` (what FEBio's
edge-to-surface potential requires) makes wire-to-wire about 14 times softer
than wire-to-tissue at the same `kc` in the example below; the weight products differ by class
(area by area, length by area, length by length), so `kc` has different units
per class; and in SI the `R_in^5` factor makes hand-picked values unreadable.
The per-point radius offset keeps `R_in` and `R_out` common standoff
parameters, and `kc` can be calibrated per class from a target force at a
target gap through `2 pi g phi(g)` (the same closed form for a point over a
plane, a wire over a plane and a wire crossing a wire). Neither is settled.
In numbers (p = 4, kc = 1, mm):

| Pair class and convention | R_in | R_out | Force at R_in | kc for the leaflet stiffness |
|---|---|---|---|---|
| Leaflet against leaflet (Wu 2022) | 0.20 | 0.50 | 1,875 | 1.0 |
| Wire against tissue, radius absorbed into R_in (r_w = 0.19, standoff 0.08) | 0.27 | 0.60 | 460 | 4.1 |
| Wire against wire, radius absorbed into R_in | 0.46 | 0.80 | 33 | 57 |
| Wire against tissue, capsule offset 0.19 | 0.20 | 0.50 | 1,875 | 1.0 |
| Wire against wire, capsule offset 0.38 | 0.20 | 0.50 | 1,875 | 1.0 |

Which convention the reference tier should match, whether FEBio's
edge-to-surface potential should gain a radius term, and whether `kc` should
remain an input or be derived from a target force and gap per class, is for
the group to decide.

## Rules the solver must apply

Derived on small test problems and confirmed by the tests and the example:

* Contact points at most `R_out / 2` apart on both sides, densified independently
  of the mechanics quadrature (`rule="lattice"` or `n_per_edge=4`). As built in a
  run since: the smooth form refines only the facets whose longest edge is more
  than twice `R_out`, to a spacing of at most `R_out`, which was enough to remove
  the crossings on the open mitral input ([contact in a run](contact_in_run.md)).
* No nodal move larger than `R_out` in one step; a collision check that cuts
  the step. The `min_distance` guard against `r_min` is available.
* Full tangent first (`project=False`); the projected tangent is the fallback
  when the full one fails to give a descent direction.
* Self-contact exclusion by body and topology (`exclusion="neighbors"`) plus
  the reference distance, never the reference distance alone. That is also
  FEBio's default (`exclude_neighbors` 1), which `from_febio_block` applies
  when the input does not set it. An earlier version of this note and of the
  reader had the default the other way round; corrected November 28, 2026.

## How this lines up with FEBio, MFEM and the FEBio-MFEM framework

* FEBio: the `ContactInterface` protocol mirrors `FEContactInterface` (update
  the pairing, add to the residual and the stiffness, augment, commit) and the
  parameter names are FEBio's, so a `.feb` contact block maps one to one. This
  is how Ryan Black's FEBio-MFEM framework (github.com/JolleyLab/FEBioMFEMiFSI)
  is organized: FEBio's object model (`FESolver`, `FESurfaceLoad`, domains)
  over MFEM numerics. It is cited here for that organization of the mechanics,
  not for anything fluid.
* MFEM: `ContactPotentialTerm` has the shape of a `NonlinearForm` (energy,
  residual as `Mult`, `linearize` as `GetGradient`), and `ContactTangent` is an
  `Operator` with `Mult` and `MultTranspose`, matrix-free by default, assembled
  on request (`assemble` returns a BSR matrix for preconditioners or a direct
  solve). Partial assembly in the MFEM sense is not attempted.
* Warp: selection (`HashGrid`, pair list) is separate from evaluation so the
  evaluation differentiates cleanly on `wp.Tape`; everything in the Newton body
  is graph-capturable; the tangent is available as an action and as a
  `warp.sparse` BSR matrix.

## What differentiates, and what does not

The contract the rest of FEBio-Warp (adjoints, PyTorch, JAX) can rely on
(tests: `PairKernelTests`, `CoreBranchTests`, `DifferentiabilityTests`):

* In reference-weight mode (the default), energy, nodal force and tangent
  action are exact derivatives of one another with respect to the nodal
  positions. In `weight_mode="current"` the integration weights are held fixed
  in both the residual and the backward pass, as FEBio holds them in its
  residual: the tape gradient still equals `residual()`, but the force is then
  not the gradient of the energy.
* The contact stiffness table (`kcs`, hence `kc` per class) receives gradients
  on the tape. `ContactPotentialTerm.residual_parameter_vjp(state, lam)` returns
  `lam^T dR/dkc` per class, the term an equilibrium adjoint needs after solving
  `K^T lam = dJ/dx`; verified against finite differences.
* Not differentiated, by design: the pair list (piecewise constant in the
  positions; selection is a separate step), `R_in`, `R_out`, `p` and the radius
  offsets (they enter through `c1`, `c2` and the nondimensional law and are
  treated as fixed model data), and the integration weights in current mode.
  Making the radii or `R_in`, `R_out` differentiable would be a contained
  change (they are arrays and scalars in the same kernels) if a fit ever needs
  them.
* Second derivatives with respect to positions come from the analytic pair
  Hessian (`linearize`), not from differentiating the tape twice.

## Coupling to PyTorch and JAX

`ContactPotentialTerm.energy_and_gradient(state)` records the energy on a tape
and returns the device gradient, which a `torch.autograd.Function` or
`jax.custom_vjp` can wrap through `wp.to_torch`, `wp.to_jax` and `wp.from_jax`
without copies. Second derivatives come from the analytic pair Hessian
(`linearize().apply` for a Hessian-vector product, `assemble()` for the
matrix), not from a tape of a tape, which Warp does not provide; the frameworks
consume the action as a linear operator for Gauss-Newton, Newton or adjoint
solves. The pair list is selected separately and never differentiated; with
`w_tol = 0` the energy is C2 in the positions, because the potential and its
first two derivatives vanish at `R_out`.

## Not yet implemented

* `check_intersections` from `FEContactPotential` (reference tier only).
  Element-pair activation for `w_tol` and `R0_min` is built for a run
  (November 30, 2026).
* `SlidingContact` (penalty and augmented Lagrangian with Coulomb friction,
  `wp.Mesh` closest-point queries) and `TiedContact`, behind
  `ContactInterface`. Sticky contact is built in its penalty form, as a term
  of a run (`contact/sticky.py`, "Sticky contact" above), with release by
  `max_traction` and `snap_tol`; its augmented Lagrangian form, a tri3
  secondary and its gradients are not. One case of sliding contact is built since, as a term
  of a run and not behind this seam: FEBio's `sliding-elastic` with the
  tension flag, penalty only and without friction, against a fixed rigid
  surface (`contact/sliding_elastic.py`,
  [shape_enforcement.md](shape_enforcement.md)).
* FP32 kernels: the module is FP64; the nondimensional law is the preparation
  for an FP32 variant once the linear solve is validated against FP64.

## Run

```bash
python -m unittest discover -s tests -v
python examples/contact/point_spacing.py
```

## References

* Kamensky D, Xu F, Lee C-H, Yan J, Bazilevs Y, Hsu M-C. A contact formulation based on a volumetric potential: Application to isogeometric simulations of atrioventricular valves. Comput Methods Appl Mech Eng 2018;330:522-546. doi:10.1016/j.cma.2017.11.007
* Wu W, Ching S, Maas SA, Lasso A, Sabin P, Weiss JA, Jolley MA. A computational framework for atrioventricular valve modeling using open-source software. J Biomech Eng 2022;144(10):101012. doi:10.1115/1.4054485
* Wu W, Ching S, Sabin P, Laurence DW, Maas SA, Lasso A, Weiss JA, Jolley MA. The effects of leaflet material properties on the simulated function of regurgitant mitral valves. J Mech Behav Biomed Mater 2023;142:105858. doi:10.1016/j.jmbbm.2023.105858
* Aslan S, Mangine NR, Laurence DW, Sabin PM, Wu W, Herz C, Unger JS, Maas SA, Gillespie MJ, Weiss JA, Jolley MA. Simulation of transcatheter therapies for atrioventricular valve regurgitation in an open-source finite element simulation framework. Ann Biomed Eng 2026. doi:10.1007/s10439-025-03959-w
* Zelonis CN, Maheshwari J, Wu W, Maas SA, Aslan S, et al. Integrated open-source framework for simulation of transcatheter pulmonary valves in native right ventricular outflow tracts. arXiv:2507.06337 (2026). doi:10.48550/arXiv.2507.06337
* Maheshwari J, Wu W, Zelonis CN, Maas SA, Sunderland K, et al. Effect of right ventricular outflow tract material properties on simulated transcatheter pulmonary placement. J Mech Behav Biomed Mater 2026. doi:10.1016/j.jmbbm.2026.107642
* Maas SA, Ellis BJ, Ateshian GA, Weiss JA. FEBio: Finite elements for biomechanics. J Biomech Eng 2012;134(1):011005. doi:10.1115/1.4005694
