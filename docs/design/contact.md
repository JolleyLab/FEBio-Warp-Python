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
| `contact/sliding_elastic.py` | Added November 28. `SlidingElastic`: FEBio's `sliding-elastic` interface with the tension flag, penalty only and without friction, against a fixed rigid surface, as a term of a run. Since December 7 also `laugon` AUGLAG (`SlidingElasticAugmented`; `tests/test_sliding_elastic_auglag.py`); since December 8 `contact force` and `contact traction` in both forms, and `nodal_force` ([output.md](output.md), section 3.10; `tests/test_sliding_elastic_outputs.py`). See [shape enforcement](shape_enforcement.md), sections 3, 4 and 7. |
| `contact/anchored.py` | Added December 2. `AnchoredPoints`: points of a primary surface held to kept material points of a secondary surface by a penalty on the whole gap vector, the term of which FEBio's `sticky` and `tied-node-on-facet` are settings. See [The anchored-point term](#the-anchored-point-term) below. |
| `contact/tied.py` | Added December 2. `TiedNodeOnFacet`: FEBio's `tied-node-on-facet` in its penalty form: every primary node with a projection (within `max_distance`) is tied when the interface is activated and never released; `special`, `offset_shells`, a penalty on a load curve. See [Tied contact](#tied-contact-node-on-facet-penalty-form) below. |
| `contact/sticky.py` | Added November 29; since December 2 a setting of the anchored-point term. `Sticky`: FEBio's `sticky` interface in its penalty form, as a term of a run: a node of the primary surface that crosses the secondary surface is attached to the point it meets and held there. Attach on crossing or within `snap_tol`, release above `max_traction`; `gap_offset`, `flip_secondary`, a penalty on a load curve; a tri3 or quad4 primary, also on a rigid body the input moves, and a quad4 secondary. See [Sticky contact](#sticky-contact-penalty-form) below. Since December 6 also `laugon` AUGLAG (`StickyAugmented`, [below](#sticky-contact-by-augmented-lagrangian)). |
| `contact/sliding_pair.py` | Added December 2. `SlidingElasticPair`: the same interface where the secondary surface can move: forces on both surfaces, FEBio's stiffness, two passes, `auto_penalty`, `offset`, `tension` 0 or 1; quad4 and tri3 facets (tri3 added December 6). See [Sliding-elastic between two deformable bodies](#sliding-elastic-between-two-deformable-bodies) below. |
| `contact/sliding_friction.py` | Added December 2. The stick and slip states of that interface: FEBio's friction (`fric_coeff`, `slip_tol`) and its stiffness with `knmult` 1. See [Friction](#friction) below. |
| `contact/sticky.py` | Added November 29. `Sticky`: FEBio's `sticky` interface in its penalty form, as a term of a run: a node of the primary surface that crosses the secondary surface is attached to the point it meets and held there. Attach on crossing or within `snap_tol`, release above `max_traction`; `gap_offset`, `flip_secondary`, a penalty on a load curve; a tri3 or quad4 primary, also on a rigid body the input moves, and a quad4 secondary. See [Sticky contact](#sticky-contact-penalty-form) below. |
| `contact/closest_point.py`, `contact/edge_to_surface_sliding.py` | Added December 5 (Handoff AE). FEBio's closest point projection on tri3 and quad4 facets, shared with the anchored-point term; `EdgeToSurfaceSliding`: FEBio's `edge-to-surface sliding contact`. See [Edge-to-surface sliding contact](#edge-to-surface-sliding-contact-febios-form) below. |
| `contact/tied_elastic.py` | Added December 2. `TiedElastic`: FEBio's `tied-elastic` interface in its penalty form: the integration points of the primary surface are tied to the points of the secondary they project on at activation, at the separation they have then. See [Tied-elastic contact](#tied-elastic-contact) below. |
| `tests/test_contact_potential.py` | Law continuity; force against finite differences of the energy and tangent action against finite differences of the force, in the blend region, in the stiff core, and with radius offsets; assembled symmetry; PSD projection; tape gradient in both weight modes; parameter adjoint against finite differences; exclusion rules; guards for coincident and overlapping points; pair classes; current weights; pair multiplicity; BSR against the matrix-free action; FEBio block translation; FEBio's contact diagnostic check; metrics. FP64. Run on CPU and on a GPU: `FEBIO_WARP_TEST_DEVICE=cuda:0` runs the same checks on a GPU, and one graph-capture test runs only there. |
| `tests/test_contact_from_model.py`, `tests/test_contact_in_run.py`, `tests/test_contact_objectives.py`, `tests/test_contact_intersections.py`, `tests/test_sliding_elastic.py` | The tests of the files added November 28: a FEBio record to contact parameters, contact in a run against FEBio, the smooth measures, the intersection test, and the sliding-elastic interface. `tests/test_sticky.py`: the sticky interface against FEBio on seven small cases, its forces, stiffness and attachment state. `tests/test_tied.py`: the tied interface against FEBio on suite `co26` and six small cases. |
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
  surfaces and segment length times rule weight for lines; FEBio's contact
  potential has these weights since its commit `95d1998a` (develop, December
  2, 2026; `contact="febio-dev"` in a run). `weight_mode="current"`
  switches to current Jacobians as FEBio 4.13.0 does (`UpdateSurface`), for
  both of its interfaces (`contact="febio-4.13"`; FEBio's edge-to-surface
  contact potential has reference weights since its commit `a2a2bdac`); FEBio does not
  differentiate those weights and neither does this module in that mode, so the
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

## The anchored-point term

Added December 2, 2026 (Handoff K, K2-0): `contact/anchored.py`. Decision W3 of [valve_workflow.md](valve_workflow.md#8-decision-points), option (c), built for points at nodes.

**One force.** FEBio's `sticky`, `tied-node-on-facet`, `tied-elastic` and the stick state of `sliding-elastic` are the same force ([valve_workflow.md](valve_workflow.md#41-the-same-contacts-read-from-febios-source-and-its-test-suite), section 4.1): one spring of stiffness penalty times area between a point x of the primary surface and a point q(r, s) of a facet of the secondary surface whose facet coordinates are kept once chosen, the anchor. With g = x - q(r, s) the whole gap vector, the traction is t = penalty g, the force is -A t on the point and +A H_l(r, s) t on node l of the facet, and the stiffness is A penalty N N^T (x) I with N = (1, -H_0, ..., -H_3). With the anchor held the force is linear in the nodal positions and that stiffness is its exact derivative, symmetric and constant.

**Each FEBio interface is one setting** of `AnchoredPoints`:

| Setting | `sticky` (`contact/sticky.py`) | `tied-node-on-facet` (`contact/tied.py`) | `tied-elastic`, the stick state of `sliding-elastic` (built since as terms of their own: the sections "Tied-elastic contact" and "Friction" below) |
| --- | --- | --- | --- |
| Points | Nodes of the primary surface | The same | Integration points of the primary facets |
| Anchor found by | FEBio's closest point projection, special cases on | The same; `special` switches the special cases | A ray along the primary normal, within `search_radius` |
| Chosen (`chosen`) | `ON_CROSSING`: in every update, for a point without one, when it is behind the surface (`snap_tol`, `flip_secondary`) and the penalty is not zero | `AT_ACTIVATION`: once, for every point with a projection within `max_distance` | At activation; or the projection of the last converged step |
| Released | Above `max_traction`, if that is above zero | Never | Never; or on slip (`fric_coeff`) and in tension |
| Gap held | The point is the node moved by `gap_offset` along its reference normal | The node, less the shell offset along the facet normal as it is now (`offset_shells`) | The gap found at activation; or zero after `offset` |
| Area | Reference area of the primary surface at the node | The same | Current, per integration point |

**What `sticky` on `main` already was, and what moved.** `Sticky` was this term with the first column fixed in its code. Its kernels (projection with its special cases, the attachment and release tests, forces with the cap, stiffness, the product with a vector), the areas and normals per node, and the class with its attachment state moved to `contact/anchored.py` unchanged; the settings that were constants became arguments (`chosen`, `special`, `max_distance`, a shell offset per point). `contact/sticky.py` keeps the description of FEBio's interface, the coverage of its record and `Sticky`, now the setting of the first column. No behavior of `sticky` changed: on CPU the displacements of all states of its seven small cases and of `co42` with held components are the same numbers bit for bit before and after, with the same iterations per time step; on a Tesla P100 the seven cases agree to 3e-15 and `co42` has the same time steps, iterations and attachment counts (its states agree to 4e-7, the spread of that run on a GPU from one run to the next in the step that frees the strip).

**The anchors and the State.** The anchors are history. The term keeps those of the state being solved and of the last converged state, and a kept State carries them as host arrays in its restart record: `state.restart.terms[term.name]` is `{"facet": (P,) int32, "where": (P, 2) float64}`, per primary point in the order of `term.primary_nodes`, with facet -1 for a point that is free. That layout is the same for every setting and is meant to stay: it is what a reverse sweep would read to hold each state's anchors as the forward run found them (decision S3 of [sensitivity.md](sensitivity.md)).

**What is differentiable.** Between events the term is a set of linear springs with an exact, constant tangent, and the penalty is a device array that would carry a gradient. The adjoint still refuses a system with the term (`adjoint_ready` False), for every setting, because the reverse sweep does not yet put the anchors of each state back. Two things are not derivatives and would stay so: the choice and the release of an anchor (events, held as found), and, with the shell offset of a tied interface, the stiffness, in which FEBio leaves out the turning of the facet normal.

## Sticky contact (penalty form)

Added November 29, 2026: `contact/sticky.py`, `tests/test_sticky.py`. FEBio's `sticky` interface in its penalty form: a node attaches when it crosses the secondary surface, or comes within `snap_tol` of it, and is released above `max_traction`. Release and `snap_tol` were added on November 30, with the boundary condition `rigid` that the suite's peel input needs ([constraints.md](constraints.md)). The published mitral clip repairs use it with both at zero ([valve_workflow.md](valve_workflow.md), sections 4 to 4.2). Its augmented Lagrangian form is built since December 6 ([Sticky contact by augmented Lagrangian](#sticky-contact-by-augmented-lagrangian), below).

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

**Known gaps: not compared with FEBio.** A time step that fails, or is cut back, and is tried again while nodes are attached, in the penalty form: the attachments of the last converged state are restored, which is tested on the term alone. (With AUGLAG one such step is compared, `sa_mc_clip_c`, below.) Release under BFGS is compared only on `co42`, which needs the suite checkout; the stored cases with release ask for full Newton. The special cases of the projection (a point that projects on no facet at its nearest node: the neighboring facets, an interior edge, the nearest node itself), as on a curved secondary, which the sticky cases do not reach: their secondaries are flat when the nodes attach. The interior edge is compared since December 2 through the tied interface, which shares the projection (`ti_ridge`); the other two are not. A tri3 primary on a deformable body (tri3 is compared on a rigid arm, a deformable primary with quad4). `co42`, `sh30` and `sh31` as published, which wait for rigid bodies with unknowns. Two corners where this code differs from FEBio by intent are row 8f of [deviations.md](deviations.md).

**Not built.** A tri3 secondary; a load curve on a setting other than the penalty (`max_traction`, `snap_tol`, `gap_offset`, `search_tolerance`, `flip_secondary`), refused with the reason since it would be read as a constant; a search structure for the nearest node (a loop over the secondary nodes on the device, for the primary nodes that are not attached, and only while the penalty is not zero).

**Gradients: not planned** (decided November 30). The adjoint refuses a system with the term, with the reason, so that a gradient through such a model fails where it would otherwise be wrong: the attachments are kept for the state being solved, not per stored state, and the reverse sweep would need them per state.

**For the FEBio team** ([deviations.md](deviations.md), section 5, questions 18 to 20): the offset normal that does not turn; a projection without a search radius; and the nearest node as the projection, which keeps facet coordinates (0, 0) with the node's position.

## Sticky contact by augmented Lagrangian

Added December 6, 2026 (Handoff AG, piece AG4e): `StickyAugmented` in `contact/sticky.py`, the multipliers in `contact/anchored.py`, `tests/test_sticky_auglag.py`, cases from `references/small_problems/generate_sticky_auglag.py`. FEBio's `sticky` with `laugon` AUGLAG (or 1).

**What FEBio does** (`FEStickyInterface`, develop). Each primary node keeps a Lagrange multiplier Lm, a vector, zero at the start. The traction is t = Lm + penalty g in `LoadVector` (also under the cap) and in the release test of `Update`, which sets Lm back to zero with the gap when it releases a node; `StiffnessMatrix` is the penalty's alone. `Augment` is called after each converged iteration (FESolver::Augment; FEBio's solver runs augmentations only when an active interface has AUGLAG): L0 = |Lm| and L1 = |Lm + penalty g| over all primary nodes (g is zero for a free node), the change |L1 - L0| / L1 (zero when L1 is at most 1e-10) against `tolerance`, not converged before `minaug` augmentations and converged from `maxaug`; if not converged, Lm += penalty g at every node and the iteration goes on from a residual computed after an update of the model. The root mean square of |g| over the attached nodes is logged ("tied interface # n", "gap function") and not tested. Lm is not reset at the end of a time step; it is part of what FEBio serializes, so a time step that is tried again starts from the multipliers of the last converged state.

**What is built.** All of the above: the multipliers per primary node on the device beside the attachments, kept on a converged step and restored with them (also in the restart record, key `multiplier`), read by the force, cap and release kernels only with AUGLAG, so the penalty form runs the same kernels on the same numbers as before (`tests/test_sticky.py` unchanged). The interface takes part in the augmentation loop through `Term.augment`; with PENALTY the term does not define it, so a model without AUGLAG runs no augmentation pass, as FEBio. A `laugon` other than PENALTY and AUGLAG (or 0 and 1) is refused, as FEBio's enum for this interface has no other value. Gradients: none, as for the penalty form (`adjoint_ready` False); the multiplier update is a fixed-point iteration on top of the solve, and a reverse sweep would hold the converged multipliers as data of each state.

**Checked against FEBio develop** (`febio_dev/`, FEBio's choices; CPU and a Quadro RTX 8000): FEBio's total of iterations, every augmentation report of each interface in order (normal force change and gap norm, within 4.7e-7 of FEBio's 7 digits, reports of a failed step included; `febio_dev/sa_reports.json`, read from FEBio's logs), and the logged values.

| Case | What it is | Iterations, augmentation passes | Values |
| --- | --- | --- | --- |
| `sa_block_on_slab` | `st_block_on_slab` with AUGLAG, `tolerance` 0.01 | 145, 58 | 8.3e-13 |
| `sa_block_released` | `st_block_released` the same way: release and cap with the multiplier | 151, 57 | 8.3e-13 |
| `sa_grasp_quad4` | `st_grasp_quad4` with `laugon` 1; many time steps end at `maxaug` | 446, 139 | 1.7e-12 |
| `sa_mc_clip_c` | The mini clip through its third step, both grasps AUGLAG, `tolerance` 0.01; one time step cut and tried again | 1288 in the 82 time steps through 0.0288644, 297 reports per grasp | 1.9e-11 (CPU), 1.1e-9 (GPU) outside stage b |

The mini clip is compared through time 0.0288644: at the next time step FEBio develop's own runs with 8 and 4 threads part (18 and 19 iterations), as do this code's runs on CPU and GPU; the strips are at the convergence floor there. With the published model's settings (`tolerance` 1e-6, `minaug` 2, `maxaug` 20) FEBio develop takes 23230 iterations in the third step and stops with an error, so the case uses 0.01.

## Tied contact, node on facet (penalty form)

Added December 2, 2026 (Handoff K, K2-1): `contact/tied.py`, `tests/test_tied.py`. FEBio's `tied-node-on-facet` in its penalty form, as the second setting of the [anchored-point term](#the-anchored-point-term): a suture line, an edge-to-edge stitch or a sewn-in patch whose edges are brought together.

**What FEBio does** (`FEBioMech/FETiedInterface.cpp`, `FETiedContactSurface.cpp`, `FECore/FEClosestPointProjection.cpp` at `e4df3f8`).

| | FEBio | Where |
| --- | --- | --- |
| Activation | Once, when the step in which the interface starts to act begins: every primary node is projected on the secondary surface by the closest point projection that `sticky` uses (no search radius). A node with a projection q is tied to it if `max_distance` is 0 or its distance to q is within it. No test of the side, none of the penalty. The facet and its coordinates are kept for good | `Activate`, `ProjectSurface` |
| `special` | 1 by default. It switches the special cases of the projection (the facets one ring out, an interior edge, the nearest node). With 0 a node that projects inside no facet at its nearest node is not tied | `FEClosestPointProjection::HandleSpecialCases` |
| Gap | g = x - q(r, s) - nu off, with nu the unit normal of the kept facet at the kept coordinates now, and off the shell offset: with `offset_shells` 1, half the thickness of the shell element the primary node belongs to, else 0 | `Update`; `FETiedContactSurface::Init` |
| Force, stiffness | Those of the anchored-point term, with the reference area per node. The stiffness has no part for the turning of nu, so with a shell offset it is not the derivative of the force | `LoadVector`, `StiffnessMatrix` |
| Release | None. At penalty zero the nodes are tied and carry no force | |
| `node_reloc` | With 1, a tied node is moved onto its projection at activation: its reference and current positions become q + nu off, and its displacement stays zero. **The elements do not follow.** Seen in a run (the blocks of `ti_blocks`, FEBio 4.13.0): the positions that result are those of the run without `node_reloc` to 1e-5, not those of a mesh with the moved nodes at rest. Our reading of why: a solid element takes the deformation gradient from the inverse reference Jacobian it stored when its domain was initialized (`FESolidElement::m_J0i`, `FESolidDomain::defgrad`), before the interface is activated, while the integration weights (`FESolidDomain::detJ0`) and the displacement that is written out read the moved reference position | `ProjectSurface` with `bmove`; `FEModel::Init` |
| Outputs | The traction per node (`contact traction`); the surface class does not override the gap, the facet pressure or the contact area | `FETiedContactSurface` |

**What is built.** `TiedNodeOnFacet`: the anchored-point term with anchors chosen at activation and never released, `max_distance`, `special`, `offset_shells` and a penalty that may be on a load curve; at time zero for an interface of the model and when its step starts for one declared in a step. The handoff's statement that `node_reloc` "moves the node onto the surface first" holds for the node and not for FEBio's elements, so `node_reloc` 1 is refused with that reason: following FEBio would take elements with the reference gradients of one mesh and the weights of another, and a mesh that is simply moved is not FEBio's result. Which of the two is wanted, if either, is a decision for MJ and question 27 for the FEBio team. No suite input and no lab input sets it.

**Checked against FEBio 4.13.0** (`references/small_problems`, written by `generate_tied.py`; `tests/test_tied.py`; CPU and a Tesla P100, December 2, 2026). The anchors are chosen before the first iterate, so the result does not depend on the iterates.

| Case | What it is | Displacement | Stress | Iterations |
| --- | --- | --- | --- | --- |
| Suite `co26` | Two blocks of hex8 (91 nodes) with matching faces that touch, pulled apart by 1 in ten time steps; 9 nodes tied; BFGS, run with FEBio's strategy | Norm of the solution 2.6e-13 from the suite's stored value | | The stored 10 steps and 30 iterations |
| `ti_blocks` | Faces that do not match (16 nodes on 4 facets) and start up to 0.12 apart: the first time step closes the gap vector | 1.6e-12 | 1.6e-12 | FEBio's in all 10 |
| `ti_blocks_max_distance` | The same with `max_distance` 0.07: 8 of the 16 nodes are tied | 1.6e-12 | 2.9e-12 | FEBio's in all 10 |
| `ti_blocks_in_step` | The interface declared in the second of two steps, penalty on a load curve; tied where the nodes are when the step starts | 1.7e-12 | 1.9e-12 | FEBio's in all 10 |
| `ti_ridge` | Four nodes above a ridge of the secondary surface, which project inside neither facet at their nearest node: tied to the ridge edge by the special cases | 1.7e-12 | 1.3e-12 | FEBio's in all 10 |
| `ti_ridge_not_special` | The same with `special` 0: those four are not tied (8 of 12) | 1.7e-12 | 1.6e-12 | FEBio's in all 10 |
| `ti_shell_on_block` | A 3 x 3 patch of quad4 shells tied to the face of a block with `offset_shells`, held half a thickness off as the face tilts | 1.5e-12 | 3.0e-12 | FEBio's in all 10 |

Largest difference over all states relative to the largest value. With the shell offset left out the last case is more than 1e-2 from FEBio. `ti_ridge` is also the first comparison with FEBio of a special case of the projection (the interior edge), which `sticky` shares.

**Not built.** Augmented Lagrangian and Lagrange multipliers (`laugon` AUGLAG, LAGMULT); `node_reloc` 1; a tri3 secondary; a load curve on a setting other than the penalty. **Not compared with FEBio:** the surface outputs (zeros for gap, pressure and area, as for `sticky`, by our reading of `FETiedContactSurface`); a tri3 primary; a tied interface in a dynamic step.

**Gradients.** Refused, as for every setting of the term. After activation nothing here is an event: without a shell offset the interface is a fixed set of linear springs, the simplest case for the reverse sweep to take up.
## Sliding-elastic between two deformable bodies

Added December 2, 2026 (Handoff K, K2-2): `contact/sliding_pair.py`, `tests/test_sliding_pair.py`. FEBio's `sliding-elastic` in its penalty form without friction where the secondary surface can move: forces on the secondary nodes, the stiffness that couples the two surfaces, two passes, `auto_penalty`, an `offset`, and the release of a point in tension when `tension` is 0. The term for a fixed rigid target ([shape_enforcement.md](shape_enforcement.md)) is unchanged and keeps that case; `sliding_elastic.term` chooses by the secondary surface.

**What FEBio does** (`FEBioMech/FESlidingElasticInterface.cpp`, `FEContactInterface.cpp`, `FECore/FENormalProjection.cpp`, `FESurface.cpp`, `CompactSymmMatrix.cpp` at `e4df3f8`). At every integration point of a primary facet, with r the point, J the current area factor and nu the current normal:

| | FEBio | Where |
| --- | --- | --- |
| Projection | In every update. The facet a point has is kept while the ray from r along nu still meets it; otherwise, of the facets the ray meets at a ray parameter above minus `search_radius`, the one with the smallest parameter | `ProjectSurface`, `FENormalProjection::Project` |
| Gap, release | g = nu . (r - q) + `offset`, positive where the surfaces overlap. The point has no facet after an update in which g exceeds `search_radius` or, unless `tension` is 1, the traction eps g is negative; it is projected anew in the next update | `ProjectSurface`, `ReleaseContactPoint` |
| Force | t = -(eps g) nu; H_k t J w on node k of the primary facet and -H_l(r, s) t J w on node l of the secondary, with nu, g and (r, s) of the update | `ContactTraction`, `LoadVector` |
| Stiffness | The slip branch with `fric_coeff` 0 and `knmult` 0: three parts, written out in the module. Not symmetric, and not the exact derivative of the force. The interface's own `symmetric_stiffness` is read and not used | `StiffnessMatrix` |
| `auto_penalty` | eps is `penalty` times a number per primary facet, E A / V with A the reference area of the facet, V the reference volume of the element under it, and E "the normal component of the compliance" of that element's material at no strain. **That E is not Young's modulus in every direction**: FEBio inverts the tangent as a 6 x 6 matrix without the factors of the shear rows (`tens4ds::inverse`) and contracts the result as a tensor, which gives 1 / E for a normal along an axis and more for an oblique one. Followed as it is: with E A / V in place of it, `co41`, whose contact faces are curved, ends 9e-4 from FEBio; with FEBio's number, 3e-12 | `FEContactInterface::AutoPenalty` |
| Two passes | A second pass with the surfaces exchanged; forces and stiffness of both are added | `LoadVector`, `StiffnessMatrix` |
| **The stiffness in a symmetric matrix** | A step's solver has a `symmetric_stiffness` of its own, "symmetric" by default. FEBio then assembles into a symmetric matrix format, which keeps one triangle of what it is given: with MKL Pardiso the entries with row >= column, so Newton factors L + L^T - D of the interface's stiffness. The converged state is the same; the iterations are not | `FESolver::MatrixType`, `CompactSymmMatrix::Assemble` |

**What is built.** `SlidingElasticPair`: one or two passes, each a set of integration points with the facet, the facet coordinates, the gap and the normal of the last update on the device; FEBio's forces; FEBio's stiffness as 64 blocks per point in contact, in a matrix of its own since its pattern follows the projections; FEBio's auto penalty for neo-Hookean and isotropic elastic materials on hex8 (and for a rigid body); the facets of the last converged state restored when a time step is tried again. In a step whose solver asks for a symmetric stiffness the term mirrors the lower triangle of its own blocks, which is what FEBio's matrix holds of them (`febio_symmetric_storage`; the equations are taken in the order of the field table, which is FEBio's for a model of solids).

**Checked against FEBio 4.13.0** (`tests/test_sliding_pair.py`; CPU and a Tesla P100, December 2, 2026). The facet of a point is chosen in the update after an iterate, so agreement at round-off needs FEBio's iterates, and with them FEBio's stiffness as stored. The references are from the build with MKL Pardiso.

| Case | What it is | Displacement | Iterations |
| --- | --- | --- | --- |
| Suite `co41` | Two blocks of hex8 pressed on a third (1,170 nodes); two interfaces of one pass, `auto_penalty`, a non-symmetric solver | Norm of the solution 1.7e-12 from the stored value | The stored 10 steps and 46 iterations |
| Suite `co07` | 1,980 nodes of hex8; two passes, `auto_penalty`, a solver that asks for a symmetric stiffness | Norm 2.7e-13 from the stored value | The stored 40 steps and 182 iterations |
| Suite `sh28` | Quad4 shells against a rigid body that the input moves (its nodes are prescribed, so the forces on it are masked); two passes, a fixed penalty | Norm 2.6e-13 from the stored value | The stored 10 steps and 32 iterations |
| `sd_blocks_one_pass` | A block with a convex face pressed onto a flat one and slid along it by nearly a facet; one pass, a fixed penalty; points come into contact, leave it and change facets | 5.3e-13 | FEBio's in all 20 |
| `sd_blocks_two_pass` | The same with two passes and `auto_penalty` on facets that are not aligned with an axis, under a symmetric solver | 5.3e-13 | FEBio's in all 20 |
| `sd_blocks_tension` | `tension` 1 and `offset` 0.03: the points act from the start and hold on as the blocks are pulled apart | 2.5e-13 | FEBio's in all 20 |

What `co07` shows about the stored triangle, same commit and input: 182 iterations with the lower triangle mirrored, which is FEBio with MKL Pardiso and the suite's stored value; 185 with the stiffness as computed; 188 with the upper triangle mirrored, which is what FEBio's skyline solver takes (run December 2, 2026, and reproduced here step for step by mirroring the upper triangle). The norm agrees to 3e-13 on the first path and to 8e-7 on the others.

**What a sliding pair costs the linear solve.** The pattern of the tangent changes whenever a point finds another facet or comes into or out of contact. On `co07` that is 263 of 349 updates. Measured on one Tesla P100 with cuDSS 0.8.0.10 (1,980 nodes, 182 factorizations, single runs after a first run that compiled the kernels; all three end with the stored values):

| Linear solver | Analyses | Time in analysis | Run |
| --- | --- | --- | --- |
| `"cudss"` (the default on a GPU) | 174 | 7.4 s | 16.8 s |
| `"cudss-padded"` (a pattern that only grows, [linear_solve.md](linear_solve.md)) | 120 | 6.0 s, and 8.3 s scattering into the union of 53,866 blocks | 17.3 s |
| `"cudss-reuse"` (the same pattern; with FEBio's strategy every solve is a factorization, so no factors are reused) | 120 | 5.9 s | 16.2 s |
| `"direct"` on the host, four threads | | | 64 s |

So nearly every factorization of a sliding pair comes with an analysis under plain cuDSS, about 40 ms each at this size, and the growing pattern saves a third of them and gives the time back in scattering: at this size the three are the same. FEBio 4.13.0 takes 11 s on this input with MKL Pardiso on four threads and 28 s with its skyline solver. The projection itself tries every secondary facet for every point without a facet, on the device; a hierarchy for a secondary surface that moves is not built, and at a valve's size it would be needed before these numbers mean much.

**Different from FEBio.** The candidates of a new projection (every facet, within the search radius on both sides of the point, where FEBio visits the leaves of an octree; the lower index wins a tie). Row 8c of [deviations.md](deviations.md) has it for the fixed target, and it holds here too.

**`auto_penalty` on any material read here (Handoff AG, piece 4d, December 6, 2026).** FEBio's `AutoPenalty` takes the material's `Tangent` at F = I, inverts it as a 6 x 6 and contracts it with the facet normal (`_isotropic_modulus` has the details). Here the same is done with the tangent of any material this code reads (`_modulus_from_tangent`): `isotropic Lee-Sacks` with `c0` scaled by `tangent_scale`, since FEBio's `Tangent` applies the scale and so its penalty depends on it, and an uncoupled material with its deviatoric tangent plus k I x I (`FEUncoupledMaterial::Tangent` at J = 1, where the pressure is zero and U''(1) = k for every volumetric form). Refused: a material that is not read, one with history, one with axes given per element. Against FEBio develop `a2a2bda`, on the blocks of `sd_blocks_two_pass` (`tests/test_clip_adjacent.py`), on CPU and a Quadro RTX 8000:

| Case | Material | Largest difference | Iterations |
| --- | --- | --- | --- |
| `ap_blocks_lee_sacks` | `isotropic Lee-Sacks` | 4.3e-12 | 139, FEBio's |
| `ap_blocks_lee_sacks_scaled` | the same with `tangent_scale` 2 | 3.7e-12 | 403, FEBio's |
| `ap_blocks_mooney` | `Mooney-Rivlin` (uncoupled, three-field) | 2.1e-12 | 143, FEBio's |

**Tri3 facets** (December 6, 2026, Handoff AG, piece 4c; `tests/test_sliding_tri3.py`). Tri3 facets on the primary surface, the secondary surface or both, and surfaces of tri3 and quad4 facets mixed. A tri3 has FEBio's surface rule FE_TRI3G3 (three points at (1/6, 1/6), (2/3, 1/6), (1/6, 2/3), weight 1/6; `FEModelBuilder::BuildSurface` sets it, as the interface does not ask for nodal integration), FETri3's shape functions, and is met by a ray as `IntersectTri` meets it (the code of the fixed-target term); the force and the stiffness are FEBio's for any facet and needed nothing new. Compared with FEBio develop a2a2bdac (MKL Pardiso) on six cases of `generate_sliding_tri3.py`, the blocks above with the hex8 of one or both blocks cut into penta6 wedges, in stages from two wedges on one hex8 to both blocks with two passes under a symmetric solver: FEBio's iterations in every time step of every case (40, 102, 97, 131, 134, 111), the displacement within 2.5e-12 and the stress within 3.6e-12 of the largest value, on CPU and a Quadro RTX 8000. Quad4 is unchanged (`tests/test_sliding_pair.py`). Refused: friction and `knmult` 1 with tri3 facets (`contact/sliding_friction.py` has the quad4 rule only), and `auto_penalty` on a tri3 facet (built for hex8 only). Suite `dm17` (tri3 from tet4, `auto_penalty`) is not runnable: its damage material, its moving rigid shell part and `auto_penalty` on tet4 are not built.

**Not built.** Augmented Lagrangian; `seg_up`; `node_reloc`; shell bottoms and `auto_penalty` on shells, which suite `co51` needs; facets other than quad4 and tri3; friction and `knmult` 1 with tri3 facets; `auto_penalty` on a material that is not read, has history or has axes per element, or on an element other than hex8 (so on no tri3 facet). With two passes FEBio adds to the plotted pressure of a point the pressure of the other surface where it projects; here each surface has the pressure of its own pass.

**Gradients.** Refused (`adjoint_ready` False). FEBio's stiffness is not the derivative of the force, and the exact one is not built for this case; the facet of a point is an event, held as found, and the release in tension is a kink of the force. The penalty is a device array and would carry a gradient once the exact tangent exists.
## Tied-elastic contact

Added December 2, 2026 (Handoff K, K2-3): `contact/tied_elastic.py`, `tests/test_tied_elastic.py`. FEBio's `tied-elastic` in its penalty form: two surfaces held at the separation they have when the interface is activated. It is the anchored-point force of [valve_workflow.md](valve_workflow.md#41-the-same-contacts-read-from-febios-source-and-its-test-suite), section 4.1, with the points at the integration points of the primary facets.

**What FEBio does** (`FEBioMech/FETiedElasticInterface.cpp`, `FECore/FENormalProjection.cpp` at `e4df3f8`). At every integration point of a primary facet, with r the point, J the current area factor and nu the current normal:

| | FEBio | Where |
| --- | --- | --- |
| Activation | Once, when the step in which the interface starts to act begins. Of the secondary facets the ray from r along nu meets at a ray parameter of absolute value below `search_radius`, the one with the smallest absolute value. The facet, its coordinates (r, s) and the gap vector G = q(r, s) - r are kept for good | `Activate`, `InitialProjection`, `FENormalProjection::Project2` |
| Gap | dg = q(r, s) - r - G: the change of the separation since activation, a vector | `ProjectSurface` |
| Force | t = eps dg; H_k t J w on node k of the primary facet and -H_l(r, s) t J w on node l of the secondary | `LoadVector` |
| Stiffness | eps J w N N^T (x) I with N = (H_k, -H_l), and a part for the change of J. With the interface's `symmetric_stiffness` 0 that is the exact derivative of the force, not symmetric; with 1, FEBio's default for this interface, the second part is replaced by its symmetric part | `StiffnessMatrix` |
| Release | None | |
| Two passes | A second pass with the surfaces exchanged | |
| `knmult` | Declared by the class and not used | |

**What is built.** `TiedElastic`: one or two passes; the anchors (facet, facet coordinates, gap vector) found at the first update, or when the step of the interface starts, and never changed; FEBio's forces; both forms of FEBio's stiffness, in a matrix of its own; a penalty that may be on a load curve. In a step whose solver asks for a symmetric matrix the term gives Newton the lower triangle of its stiffness mirrored, which is what FEBio's symmetric format with MKL Pardiso holds of a stiffness that is not symmetric (`CompactSymmMatrix::Assemble` adds the entries with row >= column). The anchors are in the restart record of a kept State under `facet`, `where` and `gap`, per integration point, the first pass and then the second.

**Checked against FEBio 4.13.0** (`references/small_problems`, written by `generate_tied_elastic.py`; `tests/test_tied_elastic.py`; the build with MKL Pardiso; CPU and a Tesla P100, December 2, 2026). The anchors are chosen before the first iterate, so the result does not depend on the iterates.

| Case | What it is | Displacement | Iterations |
| --- | --- | --- | --- |
| `te_blocks` | Two blocks whose faces do not match (36 points on 4 facets), 0.1 apart, tied and then sheared and pulled; one pass, the non-symmetric stiffness, a non-symmetric solver | 1.6e-12 | FEBio's in all 10 (3 each) |
| `te_blocks_two_pass` | Two passes and the symmetric stiffness, under a symmetric solver | 1.7e-12 | FEBio's in all 10 |
| `te_blocks_stored` | One pass and the non-symmetric stiffness under a solver that asks for a symmetric matrix | 1.7e-12 | FEBio's in all 10: 5, 6, 7, ... 14 |
| `te_blocks_in_step` | The interface declared in the second of two steps, penalty on a load curve: the separation kept is that of the step's start | 1.7e-12 | FEBio's in all 10 |

The third case shows what the stored triangle costs: the same input converges in 3 iterations per time step with the stiffness as computed, to the same states, and in 5 to 14 with one triangle of it, in FEBio as here.

**The suite's inputs.** Six have this interface: `co52` and `co53` (a rigid body with free components, two steps, augmented Lagrangian), two with a fluid and two with shells on solids. None runs yet; the coverage report names what each needs.

**Not built.** Augmented Lagrangian; `auto_penalty`, which is built with `sliding-elastic` between two deformable bodies and is to be shared from there; facets other than quad4. **Not compared with FEBio:** the surface outputs (zeros for `contact gap` and `contact pressure`, by our reading of `FETiedElasticSurface`).

**Gradients.** Refused (`adjoint_ready` False), as for sticky contact: the anchors are kept for the state being solved and the reverse sweep does not yet put them back per state. After activation nothing here is an event, and with `symmetric_stiffness` 0 the stiffness is the exact derivative of the force, so this interface is ready for the reverse sweep once the anchors are.

## FEBio's closest point projection

Handoff AE, December 5, 2026: `contact/closest_point.py`. FEBio's projection of a point on a surface of tri3 and quad4 facets and its search for the facet (`FEClosestPointProjection`), shared by the anchored interfaces (`sticky`, `tied`; `contact/anchored.py`, above) and FEBio's `edge-to-surface sliding contact` (`FEEdgeToSurfaceSlidingContact`, below).

Read at the pinned build `e4df3f8`: `FECore/FEClosestPointProjection.cpp`, `FECore/FESurface.cpp` (`project2tri`, `project2quad`, `ProjectToSurface`, `IsInsideElement`). FEBio develop at `efd9b7f` has the same projection; `FESurface.cpp` there adds one line in `Init` (a reference Jacobian), not in the projection.

- **On one facet** (`FESurface::ProjectToSurface`). tri3: x is dropped onto the facet's plane and (r, s) are its coordinates there, with H = (1 - r - s, r, s) (`project2tri`; a starting (r, s) does not enter). quad4: Newton iterations for the nearest point of the bilinear patch, from a given (r, s), at most 51 increments, converged when the squared increment is below 1e-10; if they do not converge, FEBio's walk from the centroid toward x (`project2quad`).
- **The search** (`FEClosestPointProjection::Project`, with `HandleSpecialCases(true)`, boundary projection off):
  1. The nearest surface node, by a loop over all of them, strict `<` so the first of two equally near wins. In the form for a node of the model (`Project(int nodeIndex, ...)`), with a search radius above 0 only nodes within it (squared distance against the squared radius), and a surface node that is the node itself, or whose facets contain it, is skipped.
  2. x is projected on each facet at that node, each from (0, 0) (`projectToPatch`, inactive facets skipped). Of those whose projection is inside within the tolerance (in facet coordinates: r, s >= -tol and r + s <= 1 + tol on a tri3, |r|, |s| <= 1 + tol on a quad4), the nearest projection wins.
  3. If none (`ProjectSpecial`): the facets at the nodes of those facets, a projection counting only if it is nearer than the nearest node.
  4. If none: the projection of x on an edge of a facet at the nearest node that has that node, is shared with another facet, and is met between its ends, then projected on that facet.
  5. If none: unless the nearest node lies on a boundary edge of the surface, the first facet at that node, with q the node's position and (r, s) left at (0, 0): the centroid of a quad4, node 0 of a tri3.
- **Checked against the source** (December 5): the search's projections on a quad4 start from (0, 0); `projectToPatch` skips facets that are not active (element deactivation), and nothing here deactivates facets.

**What is built.** Handoff AE, section 3. `contact/closest_point.py` holds the projection for tri3 and quad4 facets (a facet as four node indices, -1 in the fourth for a tri3) and the search with its special cases, with the self-exclusion and search radius of the form for a node of the model. `contact/anchored.py` calls the search with neither; `sticky` and `tied` still refuse tri3 secondaries (decision E1). The nearest node is found by the loop over all surface nodes (decision E4). The 14 sticky and tied small cases give the same displacements bit for bit on CPU before and after the move.

## Edge-to-surface sliding contact (FEBio's form)

Handoff AE, December 5, 2026: `contact/edge_to_surface_sliding.py`, on the projection of the section above. FEBio's `edge-to-surface sliding contact` (`FEEdgeToSurfaceSlidingContact`): the nodes of an edge (a wire, a beam) pressed onto a surface of facets by a penalty on the normal gap. Form A of this contact, `edge-to-surface sliding` in `contact/edge_sliding.py`, is a FEBio-Warp interface of its own (Handoff AD); this section is FEBio's class, which every preset runs for FEBio's type (decision F1).

### What FEBio does

Read at the pinned build `e4df3f8`: `FEBioMech/FEEdgeToSurfaceSlidingContact.cpp/.h`, `FECore/FEClosestPointProjection.cpp`, `FECore/FESurface.cpp` (`project2tri`, `project2quad`, `ProjectToSurface`, `IsInsideElement`, `SurfaceNormal`, `CoBaseVectors`), `FECore/FEModel.cpp` (`Update`), `FECore/FEElementTraits.cpp` (`FE_LINE2NI`). FEBio develop at `efd9b7f` has the same interface, projection and edge files; `FESurface.cpp` there adds one line in `Init` (a reference Jacobian), not in the projection.

**Data.** A surface constraint (`FESurfaceConstraint`, so a nonlinear constraint, read from `Constraints`). It holds an edge (`edgelist`, created as line2 with nodal integration, `FE_LINE2NI`: a point at each node, Gauss weight 1) and one surface. Per node of the edge (`FEE2SSlidingContactPoint`): the kept facet (a pointer), its facet coordinates (r, s), the facet normal there, the gap, and multipliers `m_Lm`, `m_Ln` that nothing changes from zero. Parameters and FEBio's defaults: `tolerance` 0.1, `penalty` 1, `minaug` 0, `maxaug` 0, `search_tol` 0.01, `seg_up` 0, `search_radius` 0.

**When it is updated.** `FEModel::Update` updates the nonlinear constraints after the surface-pair interfaces, every active one. The solver calls it when a time step is prepared and in every update of an iteration, the line search included. An interface declared in a step is not updated before its step. Each update (`Update`): the half-length of every segment at the current positions (`m_edge.Update`, J = |x_1 - x_0| / 2), the surface's own point data (not used by this class), then the projection below. A node's facet may change in this update if it is the interface's first update, or `seg_up` is 0, or the iteration number is at most `seg_up`.

**The projection of one edge node** (`ProjectSurface`):

```mermaid
flowchart TD
    A["Edge node at x"] --> B{"Has a kept facet?"}
    B -- yes --> C["Project x on the kept facet:<br/>new (r, s), q"]
    C --> D{"Change allowed, and (r, s) outside<br/>the facet by more than search_tol?"}
    D -- no --> G
    D -- yes --> E
    B -- "no, change allowed" --> E["Search the surface,<br/>(r, s) set to (0, 0) first"]
    B -- "no, change not allowed" --> F
    E --> H{"Facet found?"}
    H -- yes --> G["normal n at (r, s);<br/>gap g = -n . (x - q)"]
    H -- no --> F["Free: gap 0, no force"]
```

- **On a kept facet** (`FESurface::ProjectToSurface`). tri3: x is dropped onto the facet's plane and (r, s) are its coordinates there, with H = (1 - r - s, r, s) (`project2tri`; the kept (r, s) do not enter). quad4: Newton iterations for the nearest point of the bilinear patch, started from the kept (r, s), at most 51 increments, converged when the squared increment is below 1e-10; if they do not converge, FEBio's walk from the centroid toward x (`project2quad`). While a change is not allowed the node stays on its facet with coordinates outside it. A kept facet whose projection is outside, when a change is allowed, is searched for anew; a search that finds nothing frees the node.
- **The search** is the form of `FEClosestPointProjection::Project` for a node of the model, with its special cases (section "FEBio's closest point projection" above): `search_tol` is the tolerance of the inside test, `search_radius` above 0 limits the nearest surface node, and a surface node that is the edge node, or whose facets contain it, is skipped.
- **Reach.** With `search_radius` 0, as in the TPVR inputs, nearly every edge node gets a facet however far it is. A node far in front of the surface has a negative gap and carries nothing, but it is in the matrix profile.
- **The normal** is that of the facet at (r, s) in the current configuration, normalize(y_r x y_s) (`SurfaceNormal`). The gap is positive behind the facet. Nothing turns the normal: the outside is the side the surface's facets face.
- **No offsets.** No wire radius and no shell thickness. The surface is at its nodes. For FEBio's `elastic-shell` those are the front face.

**The force** (`LoadVector`, `ContactNodalForce`). For every segment and each of its two nodes, if the node has a facet:

    t  = max(0, penalty * g)                                  (m_Lm is 0)
    W  = J w = half the current length of the segment         (w = 1)
    on the edge node          + W t n
    on node l of the facet    - W t H_l(r, s) n

added to FEBio's residual (external minus internal). A node on two segments gets both halves, so its weight is the current length of wire that belongs to it. Only translations enter; a beam's rotations do not (the profile has them, `BuildMatrixProfile`, the stiffness does not).

**The stiffness** (`StiffnessMatrix`, `ContactNodalStiffness`). Per segment and node with a facet, W times the node-on-facet matrix, on the three translations of the node and of the facet's nodes. With N = (n; -H_l n), T_a = (tau_a; -H_l tau_a), N_a = (0; -H_l,a n), tau_a the tangents (`CoBaseVectors`), M the metric tau_a . tau_b, K the curvature n . y,ab, A = M + g K:

    D_1 = [A_22 (T_1 + g N_1) - A_12 (T_2 + g N_2)] / det A
    D_2 = [A_11 (T_2 + g N_2) - A_12 (T_1 + g N_1)] / det A
    Nb_1 = N_1 - K_12 D_2,   Nb_2 = N_2 - K_12 D_1

    k = t [ g (M^-1)_ab Nb_a Nb_b  -  D_a N_a  -  N_a D_a  +  K_12 (D_1 D_2 + D_2 D_1) ]
        + penalty * step(penalty * g) N N,          step(x) = 1 for x >= 0

- It is symmetric.
- On tri3 the curvature is zero, but the terms with D_a N_a remain, so a flat facet still has a geometric part. On quad4 only the twist K_12 enters, which is all a bilinear facet has.
- The weight W is held: its change with the positions is not in the matrix. So FEBio's stiffness is at most the derivative of the force at fixed wire lengths.

At g = 0 exactly the penalty part is present though the force is zero. For g < 0 the matrix is zero.

**What it does not do.**

- **No augmentation.** The class has no `Augment`; `tolerance`, `minaug` and `maxaug` are read and never used. Checked at the pin and at develop.
- **Nothing at activation.** `Activate` is that of the base class. The first projection is the first update, made when the step's first time step is prepared (`FESolidSolver2::PrepStep`, `UpdateModel`), at the positions of the last converged state: the prescribed increments of the time step are not yet applied there; they go to the right-hand side as minus K times the increment, with this interface's stiffness in K (`m_Fd`).
- **A failed time step.** FEBio writes the model before a time step and reads it back after a failure. The point data written (`FEE2SSlidingContactPoint::Serialize`) is the gap, the multipliers, the normal and (r, s). The kept facet is a pointer and is not written. So after a retry a node has the (r, s) of the last converged state and the facet of the failed attempt's last update; confirmed by case E7, and followed (decision E2).

**Checked against the source, beyond the handoff's reading** (December 5):

- Step 5 of the search keeps q at the node but (r, s) at (0, 0) of the facet it returns: the centroid of a quad4, node 0 of a tri3. The normal and the shares H_l of the force are then those of that point, not of the node; the gap is measured from the node. The same as the anchored term's port of this step.
- After a search from a kept facet, q, (r, s) and the facet are those of the search; a search that fails frees the node, also when it had a facet.
- The search's projections on a quad4 start from (0, 0); only the projection on a kept facet starts from the kept (r, s).
- `projectToPatch` skips facets that are not active (element deactivation); nothing here deactivates facets.
- The update when a time step is prepared is at the positions before the step's prescribed increments (`PrepStep` saves them in `ui` and calls `UpdateModel` without moving the nodes), not after them as the handoff's section 1.2 had it. This interface's stiffness at that update is in the matrix whose product with the prescribed increment goes to the first right-hand side. It matters when a node is at g = 0 exactly then (the penalty part is there, the force is not): case E1 sees it.

### Checked against FEBio (stage E-B)

December 5, 2026: `references/small_problems`, written by `generate_edge_contact_febio.py`; `tests/test_edge_to_surface_sliding.py`; FEBio 4.13.0 at `e4df3f8`, the pinned build with MKL Pardiso, symmetric storage, one thread (MJ, December 5: every reference with Pardiso; the skyline build gave the same references, displacements within 2.4e-16, reactions within 1e-14, the same iterations). In each case a truss segment is driven through one facet and back by prescribed displacement (down by 0.2 and back to 0.01 over 20 time steps of 0.05); the facet is the top face of one solid whose top nodes are free in z only, so the force shows in their displacement and in the reaction at the solid's held bottom nodes, which the interface does not touch. (At a prescribed component that the interface does touch, FEBio's reaction includes its force: FEResidualVector::Assemble adds it to m_Fr. The term does the same, `counts_in_reaction`; E9's prescribed tube shows it.) Penalty 100, the other settings of the TPVR inputs, full Newton, symmetric storage.

| Case | What it isolates | Displacement (largest 0.2) | Reaction at a bottom node | Iterations |
| --- | --- | --- | --- | --- |
| `es_e1_segment_through_tri3` | A tri3 (tet4 top face): gap and its sign, force, the two half weights; one end reaches the facet exactly at a time step (g = 0) | 5.0e-14 | 4.5e-13 (largest 0.95) | FEBio's in all 20 (1 x 5, 3 x 6, 4, 3, 3, 3, 4, 1 x 4) |
| `es_e2_segment_through_warped_quad4` | A warped quad4 (hex8 top face, corners 0.1 above and below), off its center: the twist K_12 | 4.3e-14 | 4.9e-13 (largest 0.57) | FEBio's in all 20 (1 x 5, 3, 4, 4, 4, 5, 4, 4, 4, 3, 3, 4, 1 x 4) |

Two things the first comparison showed. The Newton loop moves K times the prescribed increment to the first right-hand side with each term's `apply_own_tangent`; without that method the term's stiffness was missing from the product, and the time step that starts with a node at g = 0 took 1 iteration where FEBio takes 3 (E1 at t = 0.3, off by 8e-3). And the first form of the cases drove the wire back to where it started, so that on the way out an end left the facet exactly at a time step, with a converged gap of -3e-17 here: whether the next time step starts with the penalty part decided its iterations (1 here, 4 in FEBio), with the same states. The curve now ends at 0.05, between time steps.

**The stiffness against differences of the force, at held weights** (`TestStiffness`; CPU). Both wire nodes behind the facet, every component free, random displacements of 0.02, central differences with h = 1e-6. tri3: the term's matrix against differences of the term's own residual, 5e-10 relative. Warped quad4: against differences of the same force in NumPy with the closest point converged to round-off (FEBio's `project2quad` stops at a squared increment of 1e-10 and leaves it out, so its (r, s) is off by up to 1e-5, which differences with h = 1e-6 cannot take), 6.8e-8 relative; the term's force against that one, the same. FEBio's formula, transcribed, is the derivative to 1.2e-11 on such a facet; leaving K_12 out puts it 2e-2 from the differences, turning its sign 4e-2, and the test fails with K_12 set to zero. So FEBio's stiffness is the exact derivative of its force at fixed wire lengths, and what it leaves out is only the change of W.

**Plates, sliding and the search radius** (stage E-C; `TestPlate`; December 6, CPU and a P100). E3, E4 and E5 are the cases of `generate_edge_sliding.py` (FEBio 4.13.0 at `e4df3f8` with MKL Pardiso, non-symmetric storage). E6 (`es_e6_segment_search_radius`, `generate_edge_contact_febio.py`) is E1 with `search_radius` 0.3: one end of the segment within it of a facet node, the other at least 0.54 from every node, which passes through the facet with no force.

| Case | Displacement | Reactions | Iterations |
| --- | --- | --- | --- |
| `es_e3_beam_on_tri3_plate`, and `_dynamic` | 3.0e-12, 4.2e-12 (largest 0.11) | 1.8e-12, 2.7e-12 | FEBio's in all 10, all 20 |
| `es_e4_beam_on_quad4_plate`, and `_dynamic` | 4.0e-12, 3.9e-12 (largest 0.12, 0.13) | 1.6e-12, 2.4e-12 | FEBio's in all 10, all 20 |
| `es_e5_beam_slid_tol_0p3` | 1.4e-10 (largest 0.60) | 1.3e-8 (rim) | FEBio's in the first 19 of 20; the last, 19 here and 20 in FEBio |
| `es_e5_beam_slid_tol_0p01` | 9.1e-11 | 8.5e-9 (rim) | FEBio's in the first 17; then 11, 8, 10 here and 19, 7, 10 in FEBio |
| `es_e6_segment_search_radius` | 2.2e-13 (largest 0.2) | 7.0e-13 (largest 1.0) | FEBio's in all 20 |

**E5 parts from FEBio at a tie on the ridge.** Where E5's tip passes over the ridge, the projection on both facets falls outside them and the search goes on to the edge the two share (`ProjectSpecial`): x is projected on the edge and that point on each facet, and the facet kept is the first whose squared distance is strictly smaller. Both facets contain the edge, so both give the same point, and the choice is made by rounding; their normals differ, so the iterate depends on it. At t = 0.9 with `search_tol` 0.01 the two distances are equal to the last bit in our run (0.02731329821059144, the same in a NumPy transcription without fused multiply-add) and the first facet of the node's star is kept, as FEBio's rule says for an exact tie. FEBio, at positions that differ from ours by 1e-12, takes the second: made to take the second (`<=` for one run), our run follows FEBio's norms to all printed digits in the first two iterations of that time step (residual 1.198060e-2, 5.385133e-3, line search 0.158720), and parts at the next such tie. The converged states agree (1e-8). On a GPU the atomic sums of the force round differently from run to run, the ties go either way, and E5's last time step takes 9 to 20 iterations; in one of 17 runs on a P100 it did not converge in 25 reformations. So E5 is compared to FEBio's digits and iterations up to the time step of the first tie, on both devices, and to the end by its states on CPU only. This is FEBio's model at a ridge, not something to work around: a node over the edge between facets that face apart has no unique facet.

**A failed time step** (stage E-D; `TestRetries`; December 6, CPU and a P100). E7 (`es_e7_slide_with_retries`, `generate_edge_contact_febio.py`): E5's beam slid over a flat tri3 plate, the root's 0.6 along x from t = 0.5 to 0.6, `max_refs` 5 and FEBio's time stepper (`max_retries` 10, `opt_iter` 10, `dtmax` 0.05). FEBio: 30 time steps, 27 retries, 9 in the first time step and 18 in the slide, where the beam's nodes change facet in the attempts that fail. What FEBio does, read and now run: its dump holds each point's gap, multipliers, normal and (r, s) and not the facet, a pointer (`FEE2SSlidingContactPoint::Serialize`), so a retried time step starts from (r, s) of the last converged state on the facet of the failed attempt's last update (observation 2 of Handoff AE, confirmed). Both rules were measured on CPU against the same reference before decision E2 (December 6, MJ: keep the failed attempt's facet, as FEBio does; restore (r, s), gap and normal; no option for the other rule):

| Rule after a failure | Follows FEBio's times and iterations to | Every record, to there | First retried iterate of the slide (t = 0.548), residual: here and FEBio |
| --- | --- | --- | --- |
| Facet and (r, s) restored (the interim rule, removed) | t = 0.504451, the first retry of the slide; then 0.517596 here, 0.521978 in FEBio | 2.7e-12 | 0.948 and 1.610 |
| Facet of the failed attempt kept, (r, s) restored (FEBio; the term, `TestRetries`) | t = 0.546, two time steps further; then 0.569906 here, 0.567249 in FEBio | 3.6e-12 | 1.6125 and 1.6100 |

With the facet kept the run parted from FEBio two time steps further on, for a reason that was not this interface's: in the first time step, before any node has a facet to keep, the retried iterates already differed from FEBio's by 1.6e-3 (first iterate of the retry at t = 0.045: 1.564159e-4 here, 1.566715e-4 in FEBio), with either rule. The state was the beam's: FEBio's dump does not hold the integration points of a `linear-beam` part, so they keep the rotation and the curvature of the failed attempt, and ours were restored ([beams.md](beams.md), section 9; [deviations.md](deviations.md), row 8l; `docs/notes/retry_state/`). With FEBio's rule there as well (`beam_retry="febio"`, the default since December 6), E7 is FEBio's run to the end: its 30 time steps at its times, 27 retries, its iterations in every time step, every record within 3.8e-12, on CPU and a P100 (`TestRetries.test_all_time_steps`). The two rows of the table were measured with the beam's points restored; `test_beam_points_restored` keeps the second. Whether FEBio means to keep a facet that the restored (r, s) need not belong to is question 35 of [open_questions.md](open_questions.md).

**A surface's open end** (Handoff AF, AF2; `TestOpenEnd`; December 6, CPU and a P100 (`cuda:0`)). Four cases, FEBio 4.13.0 at `e4df3f8` with MKL Pardiso, non-symmetric storage: AD4's three in `generate_edge_sliding.py` and one in `generate_edge_contact_febio.py`. In each, FEBio's iterations match in every time step and every record is within 5.4e-12 of FEBio's.

| Case | What it shows, in FEBio and here |
| --- | --- |
| `es_af2_beam_past_tube_end` | A beam pressed outward in a tri3 tube (z = 0 to 2), from z = 0.5 to 2.75. The node at z = 2.25, 0.25 past the open end, is still paired: its nearest surface node is on the end ring, and the search's step on interior edges finds a point on a facet there. In the last state it is the beam's only node in contact. The nodes at z = 2.5 and 2.75 are free |
| `es_af2_beam_out_and_back` | The beam drawn out past the end and pushed back in: nodes are freed and paired again |
| `es_af2_wire_behind_distant_facet` | A held wire 1 behind a tri3 plate, `search_radius` 0. Each of its four nodes over the plate is paired with the whole distance, 1, as its gap. The two past the plate's edge are free |
| `es_af2_tip_off_flat_plate` | E5 with the plate flat. On E5's ridge, nodes tie between two facets that face apart, and rounding decides the tie (above). So E5 is compared only up to the tie and never reaches its tip leaving the plate. Here the tip slides off the plate's edge and is let go |

Two things these show about FEBio's model. Both are recorded, not worked around:

- **A node past an open end can be paired.** The beam's node 0.25 past the end is, through the search's step on interior edges (the inputs' text says so since AD4's correction). A wire at y = +0.1 in a tube of flat panels (a first form of these cases, not stored) shows the same through the diagonal of the end panel. In that form, FEBio's line search shrinks in the time step where the wire first presses, and FEBio stops at `max_refs` at t = 0.5. The term does the same, and its first iterate there matches FEBio's to all digits printed. At y = 0 the two nearest end-ring nodes are equally near, and the strict `<` of the nearest-node loop lets rounding choose.
- **A large positive gap.** With `search_radius` 0, a node behind a facet is paired at any distance. This explains the 15.9 mm gap of the AD7 diagnosis.

A first form of these cases showed a difference in the state at time zero. The term counted its force in the reaction there, but FEBio writes that state before any residual, so its reaction is zero. The term now counts in the reaction only once a time step has begun.

**In a step** (stage E-E of Handoff AE, brought forward by Handoff AF, AF1.1). The type is one of `STEP_CONSTRAINTS`: an interface declared in a step is built with the steps in which it acts, does nothing at activation, and makes its first projection, a full search from no kept facet, at the first update of its step, the one of `PrepStep` at the positions the step before ended in. Cases E8 and E9 (`generate_edge_sliding.py`; FEBio 4.13.0 at `e4df3f8` with MKL Pardiso, non-symmetric storage; `TestInSteps`): a ring of beams crimped by prescribed displacement, then let out by a tri3 tube that moves out on a load curve; E8 with the tube's interface declared in step 2, E9 with it in the model and the vessel's quad4 lumen taking the ring by interfaces declared in steps 2 and 3. On CPU and on a P100 (`cuda:0`), December 6:

| Case | Displacement | Reaction, tube (its nodes all prescribed) | Reaction, vessel | Iterations |
| --- | --- | --- | --- | --- |
| `es_e8_ring_released_in_tube` | 5.0e-13 (largest 0.1) | 2.1e-12 (largest 0.24) | | FEBio's in all 20 |
| `es_e8_ring_released_in_tube_dynamic` | 5.0e-13 | 2.0e-12 (largest 0.26) | | FEBio's in all 30 |
| `es_e9_ring_three_steps` | 2.9e-12 (largest 0.15) | 2.2e-12 (largest 0.23) | 5.9e-13 (largest 0.092) | FEBio's in all 25 |
| `es_e9_ring_three_steps_dynamic` | 2.9e-12 | 2.2e-12 | 5.6e-13 (largest 0.097) | FEBio's in all 25 |

The first comparison of E9 agreed in displacements and iterations, and not in the tube's reaction from t = 1.0 to 1.4, where the ring presses on it: FEBio's reaction at a prescribed component includes the interface's force (`FEResidualVector::Assemble`, `m_Fr[-I - 2] -= fe[i]`), and the term now counts there (`counts_in_reaction`).

### What is built, and the decisions

Handoff AE, section 3 and 6. The term `EdgeToSurfaceSliding` keeps per edge node the facet, (r, s), normal and gap, and the same at the last converged state; after a failed time step it restores (r, s), normal and gap and keeps the failed attempt's facet, as FEBio does (decision E2; case E7 above; question 35 of open_questions.md). Its restart record holds the facet too, which FEBio's dump does not: a run read back from a restart has no failed attempt to take a facet from. A free node keeps (r, s) = (0, 0), as FEBio resets them before each search. `seg_up` above 0 (December 6, 2026): each update asks whether facets may change, as FEBio's `Update` does, from the interface's first update and the Newton iteration of the time step (`State.newton_iteration`, FEBio's `m_niter`: 0 for the first residual and the line search of the first iteration, not reset by an augmentation); when they may not, a node is projected on the facet it has, inside it or not, and a node without one stays free. `es_beam_slid_seg_up_1` and `_3` (E5 at `search_tol` 0.01 with `seg_up` 1 and 3; their states differ from `seg_up` 0 by 0.8 percent) agree with FEBio to 2.6e-10 with its iterations up to the ridge tie that E5 already has. `fric_coeff` above 0, FEBio-Warp only (December 6, 2026): friction per edge node toward a committed anchor (`contact/edge_friction.py`; [beams.md](beams.md), 13.3; [deviations.md](deviations.md), row 14m); its gradients are refused. Refused: an edge other than line2, facets other than tri3 and quad4, edge or surface nodes on a rigid body with unknowns, forward sensitivities. `tolerance`, `minaug` and `maxaug` are reported as having no effect. The projection and the search are those of `contact/closest_point.py` (section above; decisions E1 and E4).

### Gradients (stage E-G)

Through the adjoint, at a State a run kept, with the pairing held as the run found it: the facet and (r, s) of each edge node are read from the State's record and given back to the term (`HISTORY_HELD` of `sensitivity/adjoint.py`), as for the anchored terms (decision S3 of sensitivity.md). The pairing is a selection, not differentiated. `penalty` is a parameter. Forward sensitivities refuse the term.

FEBio's stiffness is not the derivative of its force: it holds the weights W (half the lengths of the segments at each edge node) and leaves out their change. Newton converges with it; the adjoint needs the derivative, so `linearize(state, history, exact=True)` adds that change (`_weight_stiffness`): with W_i = sum over the segments (a, b) at node i of |x_b - x_a| / 2, the force W_i t N_i gives the blocks t v_i (dW_i/dx)^T, v_i = N on the edge node and -H_k N on facet node k. Measured against central differences of the residual with W free, at random displacements with both wire nodes behind the facet: on the tri3 of E1, 5e-11 relative for the exact tangent and 0.36 for FEBio's; on the warped quad4 of E2, 7e-8 (against the force in NumPy with the closest point converged to round-off, as in the stiffness test).

With both wire nodes driven, as in E1 and E2, W depends on prescribed components only and its change leaves the free block. The gradient checks therefore take E1 and E2 with only the lower wire node driven and the upper one free in z, which the truss presses on the facet. The gradient of the free wire node's z at t = 0.5 (both nodes pressing), with respect to `penalty`, the support's material and the wire's material and area, against central differences (`tests/test_edge_to_surface_sliding.py`, `TestGradients`):

| Case | Differences of the equilibrium at the State (`check_equilibrium_gradients`) | Differences of the whole run (`check_parameter_gradients`) | Without the change of W |
|---|---|---|---|
| E1, tri3, upper node free | 2e-6 | not run | 1.3e-2 |
| E2, warped quad4, upper node free | 1e-3 (driven wire, t = 0.65), the same for steps from 1e-2 to 1e-6 | 2e-5 | 5e-3 |
| E1, tri3, upper node free, facet moved by a `normal displacement`: its `scale` | 2e-6 | 5e-11 | |
| The same, dynamic (rhoi 0.5, alpha_f 2/3; wire density 5), through the sweep over steps (`run_gradient`) | | 6e-10 | |

A parameter of a prescribed condition (the `scale` of a `normal displacement`, a crimp depth) reaches the free components through lambda . dR/du at the prescribed ones, which the adjoint takes from a reverse pass of the taped update and residual. The force kernel reads the gap, normal and weights that the update left in work arrays, which the tape does not follow back to u, so that pass gives nothing from this term (the adjoint gave 0 against 0.72 for the `scale` above). The term therefore records its own reverse step on the tape when it computes a residual (`_record_displacement_gradient`): u.grad -= K^T R.grad, with the exact K at the pairing held. Found by the review of E-G; a second review checked it in static and dynamic runs (Newmark, alpha_f 2/3, a static step followed by a dynamic one), and the tests hold the reverse step alone against differences of lambda . R in every component.

The 1e-3 on E2 is FEBio's projection tolerance, not the gradient: the closest point on a quad4 stops when the squared increment of (r, s) is below 1e-10, and that increment is not applied (`closest_on_quad`). A solve again from the State with a parameter changed by a little moves the closest point by less than that, so (r, s) stays the State's, and the equilibrium found is that of a facet point held still, off the derivative by an amount linear in the step. Over the run, (r, s) moves far and is projected afresh in every update, and the differences agree with the adjoint (1e-6 with the wire driven, 2e-5 with a node free). The test uses the equilibrium differences on E1 and the run's on E2.

E3 (a beam on a plate) was the planned case. Gradients through `linear-beam` are not built (`elements/beam_domain.py`, `adjoint_ready` False), so E1 and E2, truss segments, take its place. Not covered: the derivative where a parameter moves an edge node off its facet or across gap 0 (a selection, piecewise), the reference positions of the wire (`<part>.reference_position` is a parameter of the truss alone; the contact keeps the input's positions), and `solve_on_tape`, whose State has no restart record and is refused, as for the anchored terms.

## Friction

Added December 2, 2026 (Handoff K, K2-4): `contact/sliding_friction.py`, used by `SlidingElasticPair`; `tests/test_sliding_pair.py`. The friction of FEBio's `sliding-elastic` in its penalty form: `fric_coeff`, `slip_tol`, and `knmult`, which FEBio sets to 1 whenever there is friction. The local branch of this piece is cut from the one of the section above, which it needs.

**Friction is the anchored-point force with a release rule** ([valve_workflow.md](valve_workflow.md#41-the-same-contacts-read-from-febios-source-and-its-test-suite), section 4.1; `FESlidingElasticInterface::ContactTraction`, `SlipTangent`, `StiffnessMatrix`, `PrepStep` at `e4df3f8`).

| | FEBio | Where |
| --- | --- | --- |
| The anchor | At the start of a time step every integration point takes the secondary facet and the facet coordinates it has then as its anchor. **They are those of the projection of the last converged state, also for a point that stuck**: the solver's `PrepStep` updates the model, which projects every point anew at that state, before it calls the interface's `PrepStep`, which takes the anchors. So a point that sticks is held, in each time step, to where it was at the end of the one before, and not to where it first stuck | `FESolidSolver2::PrepStep`; the interface's `PrepStep`, `InitSlidingSurface`; seen against FEBio on `co47`: with the first anchor kept, the third time step is 1e-5 off, and with this rule 9e-14 |
| Trial | In every residual, for a point that projects on the secondary surface now: t = eps (q_p - r - offset nu), the whole gap vector to the anchor q_p in the current configuration | `ContactTraction` |
| Stick | If the normal part of t is compressive and its shear part is below `fric_coeff` times it: the traction is t, and the point's facet and coordinates are set back to the anchor's | |
| Slip | Otherwise t = -p (nu + `fric_coeff` s), with p = eps g of the current projection and s the slip direction of the time step: the displacement of the point less that of its projection since the last converged state, in the tangent plane, over its length, or over sqrt(length^2 + (`slip_tol` sqrt(J))^2) | `SlipTangent` |
| First contact | A point without an anchor slips. With `slip_tol` 0 its slip direction is a unit vector however little it moves | |
| Stiffness | For stick, eps J w N N^T (x) I and a part for the change of the area. For slip, the full expression with its terms in `fric_coeff` and, with `knmult` 1, in the gap. Not symmetric | `StiffnessMatrix` |
| With `tension` | FEBio stops the input | `Init` |

**What is built.** The trial, stick and slip of `ContactTraction` in one kernel over the points in contact, which also sets a sticking point's facet back to its anchor as FEBio does; FEBio's two stiffness branches, transcribed with FEBio's names; the anchors and the displacements of the last converged state kept by the term, the anchors taken from a projection of that state when a time step converges; `slip_tol`; `knmult` 1 also without friction. With `fric_coeff` 0 and `knmult` 0 these kernels give the forces and the stiffness of the frictionless ones (tested), which stay in use for that case.

**Stick or slip depends on the iterates,** as the attachment of `sticky` does: the branch is chosen in every residual. So agreement at round-off needs FEBio's iterates, and a run with another Newton strategy than the input's converges to a state that differs by what one iterate moves the surfaces ([deviations.md](deviations.md), row 8e, holds for friction too).

**Checked against FEBio 4.13.0** (the build with MKL Pardiso; CPU and a Tesla P100, December 2, 2026).

| Case | What it is | Displacement | Stress | Iterations |
| --- | --- | --- | --- | --- |
| Suite `co47` | 2,016 nodes of hex8; `fric_coeff` 0.5, two passes, `auto_penalty`, Broyden with `max_ups` 10, a non-symmetric solver | Norm of the solution 2.2e-12 from the stored value; every state within 9e-13 of FEBio's log of the same input | | The stored 51 steps and 292 iterations, and FEBio's count in each of the 51 steps |
| Suite `co34` | `knmult` 1 without friction, two passes, `auto_penalty`, against a body tied to a fixed rigid one | Norm 1.2e-12 from the stored value | | The stored 20 steps and 42 iterations |
| `sd_blocks_friction` | The blocks of `sd_blocks_one_pass` with `fric_coeff` 0.3 and `slip_tol` 0.001: every point that was in contact a time step before sticks while the block is pressed down (up to 24), and within three time steps of the drag all 24 slip | 5.6e-13 | 2.7e-12 | FEBio's in all 20 |
| `sd_blocks_friction_two_pass` | Two passes, `auto_penalty`, `fric_coeff` 0.5, `slip_tol` 0.001 | 5.5e-13 | 2.5e-12 | FEBio's in all 20 |
| `sd_blocks_knmult` | No friction, `knmult` 1: the same result as `sd_blocks_one_pass` (FEBio's own two agree to 1e-10) in fewer iterations | 5.3e-13 | 3.0e-12 | FEBio's in all 20 |

FEBio's own results with and without friction on these blocks differ by 15 percent of the largest displacement. Without `slip_tol` FEBio 4.13.0 does not converge on the one-pass case in the time step in which the blocks first touch, with full Newton at `dtol` 1e-7; `co47` has no `slip_tol` and runs, with Broyden at `dtol` 1e-3.

**Not built.** Augmented Lagrangian, which the suite's other two friction inputs set (`co48`, `co44`): it needs this interface in the augmentation loop of the Newton solver, which `main` has since December 2 for the constraint terms. The plot variable `stick status`.

**Gradients.** Refused, with the term. Stick and slip is a choice made at iterates and a kink of the force; between two such events a sticking point is a linear spring to its anchor, as in the anchored-point term.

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
  `wp.Mesh` closest-point queries) behind `ContactInterface`. Sticky contact
  and tied contact, node on facet, are built in their penalty forms, as terms
  of a run and settings of one anchored-point term (`contact/anchored.py`,
  `contact/sticky.py`, `contact/tied.py`, sections above), sticky also by
  augmented Lagrangian; tied's augmented Lagrangian, a tri3 secondary, `node_reloc` and their gradients are
  not, and neither is `tied-facet-on-facet` (`tied-elastic` is built in its penalty form, section above). One case of sliding contact is built since, as a term
  of a run and not behind this seam: FEBio's `sliding-elastic` with the
  tension flag, penalty only and without friction, against a fixed rigid
  surface (`contact/sliding_elastic.py`,
  [shape_enforcement.md](shape_enforcement.md)), and since December 2 between
  two deformable bodies (`contact/sliding_pair.py`, section above), there
  with friction (`contact/sliding_friction.py`); augmented Lagrangian is not.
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
