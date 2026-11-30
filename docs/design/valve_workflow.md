# The open valve inputs: what runs, and what a repair still needs

Template for discussion, November 28 and 29, 2026 (v0.7). v0.7: sticky contact is built in its penalty form and the clip input runs and is compared with FEBio's run (sections 3, 4, 6 and 7). v0.6: the rigid parts of the clip input are read as geometry moved by the input (sections 3, 6 and 7). v0.5 adds, in section 4.2, a reading of the suture annuloplasty against FEBio's constraint types and a small check of the band's two steps. v0.4 adds section 4.2: the contact and the steps of the published repairs. v0.3 adds section 4.1: sticky, tied and sliding-elastic contact as read from FEBio's source and test suite. Design only. Nothing here is settled. v0.2 checks the reading of the clip input against FEBio's own result and corrects it (sections 3, 4, 6, 7 and decisions W1 and W2).

**What this is.** A reading of the open forward valve inputs in the FEBio model repository against the code on `main`: what each input asks for, which of it exists, and what has to be built before a repair (a clip, a suture, a changed chord) can be simulated and compared with FEBio. It ends with a proposed order and the decisions that order depends on. The contact formulation itself is in [contact.md](contact.md) and [contact_in_run.md](contact_in_run.md) and is not restated.

**How the list was made.** Each input was passed through the coverage report (`uv run -m warp_febio inspect <input>`), then read directly, and the FEBio source at `e4df3f8` was read for each feature the report refuses.

## 1. The inputs

| Input | Source | What it is | State here |
| --- | --- | --- | --- |
| `P2Prolapse_Mitral.feb` | Project 134 | Closure of a mitral valve with a prolapsing P2 segment under 13.3 kPa: 7,200 quad4 shells (isotropic Lee-Sacks), 100 chord springs in 8 sets, mass damping, leaflet self-contact, one dynamic step | Runs to the end. Leaflet stress within half a percent of FEBio over FEBio's run ([contact_in_run.md](contact_in_run.md)) |
| `Dilation_Mitral.feb` | Project 134 | The same kind of valve (7,230 quad4 shells, 95 chord springs in 4 sets) with a clip: three rigid tet4 parts (a base and two arms), two revolute joints with a prescribed rotation, two sticky interfaces between arms and leaflets, a second contact potential between leaflet and one arm that is declared in the step with `kc` on a load curve | Runs to the end since November 29, and is compared with FEBio's completed run (section 7). In FEBio's run of the file as published the clip moves but never acts on the leaflets (section 3), so the result is a completed closure of a second valve with a clip moving beside it; the same happens here |
| `FINESSE_Mitral.feb`, `FINESSE_HLHS.feb`, `FINESSE_CAVC.feb` | Project 137 | Leaflets pulled to an imaged surface, with leaflet contact | Run to the end and agree with FEBio ([shape_enforcement.md](shape_enforcement.md); [contact_in_run.md](contact_in_run.md), "One surface under two names"). Not a forward problem in the sense of this note, but they exercise the same contact and share three of the pieces below |

No open input with truss chordae has been found (decision C5 of [trusses_and_springs.md](trusses_and_springs.md)); the trusses are verified on suite problems and a generated patch.

## 2. The closure input: what would make it good, not only running

`inspect` reports `P2Prolapse_Mitral.feb` as runnable. What it still lists, and what the comparison with FEBio showed:

| Item | State | Why it matters |
| --- | --- | --- |
| Plot variables `contact gap`, `contact pressure`, `discrete element force`, `Lagrange strain`, `shell thickness`, `relative volume` | Written since November 29, through the output registry, with FEBio's types and layout (springs as domains of the plot file); each agrees with a FEBio 4.13.0 plot file on a small case ([output.md](output.md)). `inspect` lists no output of this input as "not written" | A user opens the plot file in FEBio Studio and expects these. Chord forces and leaflet strain are what a repair is judged by |
| Log file output: `element_data` (`Ux;Uy;Uz;s1;E1` per leaflet region), `face_data` (`contact gap`), `surface_data` (`contact area`) | Written since November 29, with FEBio's file names, headings and number format ([output.md](output.md), section 3.3). `Ux`, `Uy`, `Uz` are components of the right stretch tensor, not displacements. `examples/valve/mitral_closure.py` compares the written files with FEBio's: per-region mean and 95th percentile of `s1` and `E1` agree within about 1 percent at FEBio's last time | The published post-processing reads these files |
| A complete FEBio reference | FEBio 4.9.0 and 4.13.0 both end in an error at time 0.0135 of 0.02 (decision K9) | The comparison stops where FEBio stops. A closure input with a completed FEBio run is the first thing to ask for |
| The closure as a kept test | An example; not in the test tiers, since it needs a GPU and cuDSS | A change to contact or the solver is checked on it by hand today |
| A run without cuDSS | The sparse host solve works at this size; not timed on this input since it became the default for the host | Whether the input is usable on a machine without a CUDA device and cuDSS should be a stated number |
| `qn_method` BFGS and `tangent_scale` | By default full Newton with the exact tangent is used; the converged states agree. FEBio's BFGS strategy is built as the option `nonlinear="input"` ([linear_solve.md](linear_solve.md), section 6); `tangent_scale` in Newton's tangent is built as the option `material_tangent="febio"` | Both are built as options and serve to follow FEBio's iteration path and step sizes; which is the default is open (decision L6). On this input the input's BFGS with the exact tangent is the fastest measured |
| Element-pair `w_tol` | Per point pair here (decision K3) | Needed for a facet-level match of FEBio's form, not for closure |
| Speed against FEBio with Pardiso on this input | Not measured as a pair: the 8 minutes (FEBio's form) and 77 s (smooth form) here are against 2 hours 19 minutes for a FEBio build with the skyline solver | The fair number needs the Pardiso build, as was done for the project 137 inputs |
| A measure of regurgitation | Three smooth contact measures exist; none has a gradient before contact starts (piece 7b) | A valve that does not close is the case a repair starts from |

## 3. The clip input: what it asks for

Read from `Dilation_Mitral.feb`. One dynamic step of 100 increments of 1e-4 (to time 0.01), Broyden with `max_ups` 10, non-symmetric stiffness.

| Feature in the input | FEBio source | State here | Note |
| --- | --- | --- | --- |
| Three `rigid body` materials on tet4 parts (22,764 tet4 in all) | `FERigidMaterial`, `FERigidSystem`, `FERigidSolver` | Read since November 29 as geometry moved by the input (`constraints/rigid_parts.py`): the nodes are prescribed, the parts have no term and no mass. A body with a component the input leaves open is refused | Decision W1 (a). Only `center_of_mass` of the material is used |
| `rigid_fixed` on five of six components of the base (all but x) and on four of the six of each arm (all but x and the rotation about x); `rigid_displacement` in x on a load curve for all three (2 at time 0.01) | `FERigidFixedBCNew`, `FERigidPrescribedBC` | Read | The rotation of each arm about x is the one component that is an unknown in FEBio; the joint drives it |
| Two `rigid revolute joint`, augmented Lagrangian, `prescribed_rotation` 1 with the angle on a load curve (70 degrees) | `FERigidRevoluteJoint` | Read as the motion it prescribes: the arm is placed at the angle ([deviations.md](deviations.md), row 8d) | With the fixed and prescribed components above, the joints leave no free motion: each arm translates in x with the base and turns about the x axis by the prescribed angle. Confirmed on FEBio's result (section 7), with two points the first reading missed. The pivot is the `center_of_mass` declared in the material, (0, ±1.55, 0), which is also the joint origin; it is not the centroid of the arm's mesh, which lies 3.56 away in z, so the arm swings and the declared center must be read. And the sign: the angle is that of the base (`body_b`) relative to the arm (`body_a`), so the arm turns by minus the `rotation` value. The joint follows the angle by a penalty that FEBio raises itself (`auto_penalty`, from 5 to about 7.6e4 in the first step) with augmentations. See decision W1 |
| Two `sticky` interfaces, penalty 1000 on a load curve, `gap_offset` 0.2, `flip_secondary` 1; primary is the tri3 surface of an arm (530 and 561 facets), secondary the quad4 leaflet | `FEStickyInterface` | Built November 29 in its penalty form (`contact/sticky.py`; [contact.md](contact.md#sticky-contact-penalty-form)) | Section 4. Neither acts in FEBio's run of this file, nor here (section 7); see below the table |
| A second `contact potential` (leaflet against the tri3 surface of one arm), declared inside the step, `kc` on a load curve, `w_tol` 0.2 | `FEContactPotential`, `FEAnalysis::Activate` | Both run: the nodes of a rigid part that the input moves are prescribed, so a surface on it is a surface like any other whose points follow the body | Not compared with FEBio as a force: no small case of a contact potential against a moving rigid part exists yet (piece 5). Its curve is zero until time 0.0099 and reaches 1 at 0.01, and the arm is farther from the leaflet than `R_out` then, so it adds no force in this file |
| `mass damping` with a load curve on `C` | `FEMassDamping` | Runs. The curve is 1 at all times in this input | Built: a coefficient times a curve, as `nodal_load` already does ([dynamics.md](dynamics.md)) |
| Plot variables `reaction forces`, `surface reaction force`, and those of section 2 | `FEBioMechPlot` | `reaction forces` and those of section 2 are written since November 29 ([output.md](output.md)); `surface reaction force` is not | |

The shell domain of this input also carries `secant_stress` and `secant_tangent`, both 0, which FEBio Studio writes out. That is FEBio's default (the stress and tangent of the material), so the coverage report reads it; with 1 it is refused, since the secant forms are not built (`tests/test_domain_settings.py`).

Three things about the input itself, for whoever knows its history:

- Its load curves run to time 0.05 (a second sticky interface that switches on at 0.03, a clip translation from 0.02 to 0.03), and the step ends at 0.01. It reads as the first stage of a longer procedure.
- The load curve of the first sticky penalty has its points out of order in time (`0,0`, `0.00999,0`, `0.001,1`, `1,150`). FEBio does not sort them (`FELoadCurve::Init` copies the points; `PointCurve::value` does a binary search that assumes order). Followed through, the curve is zero before time 0.00999 and then jumps to the line through the last two points (2.34 at time 0.01). A reader that sorts the points gets a different curve: 1 at time 0.001, falling to zero at 0.00999. To match FEBio the points must be kept in file order and searched as FEBio searches them. That is what `LoadController.value` does (`model/model.py`, with FEBio's binary search written out), the coverage report has a note on any curve whose points are out of order, and a curve of this shape is one of the 16 that `lc_extend_modes` compares with FEBio (`tests/test_load_curve_extend.py`).
- No FEBio result is published with it. FEBio 4.13.0 runs it to the end as written (section 7), so a reference for the first stage exists.

**What the first stage exercises in FEBio's run.** Less than its list of features suggests. The first sticky penalty is zero until the last time step (the curve above); the second is zero until time 0.03; `kc` of the second contact potential is zero until the last two steps. Measured on FEBio's plot file, the nodes of the two arm surfaces (moved by `gap_offset`) are never nearer than 1.30 (anterior) and 2.14 (posterior) to a node of the leaflet surface they are paired with, and 1.30 and 4.72 at the end; the largest leaflet displacement increment of the last step shows no jump. So nothing attaches and the arms exert no force on the leaflets: the leaflet result of this file is a closure under pressure, with leaflet self-contact, of a valve that differs from the one in `P2Prolapse_Mitral.feb`, and FEBio completes it. The file as published is therefore a reference for the motion of rigid parts, for parameters on load curves, for an interface declared in a step, and for a second complete closure. It is not a reference for the force of a sticky interface or of contact against a rigid part; those need small generated cases run in FEBio (pieces 5 and 6), and the grasp itself needs the later stages of the procedure (decision W2).

## 4. Contact for a repair

What the two open inputs and the published setups use, against what exists.

| Kind | FEBio name | Used for | State | What it needs |
| --- | --- | --- | --- | --- |
| Leaflet against leaflet | `contact potential` | Coaptation | On `main`, FEBio's form and the smooth form | Element-pair `w_tol`; cutting the step on a crossing; gradients in the radii and the exponent (`kc` has one) |
| Leaflet against a device or a rigid part | `contact potential` with one surface on another part | Clip arm against leaflet; later a ring or a device | Two bodies work on `bk_contact_potential_patch` and suite `co62` (hex8 against hex8); not with a rigid part, and not yet tried with shells against tri3 facets of a solid. `bk_ring_in_tube` does not run yet | Contact points on a rigid surface that follow the body (`kc` on a load curve and a `contact potential` declared in a step are built) |
| Grasp | `sticky` | Clip arm holding a leaflet | Built November 29 in its penalty form: attach on crossing, no release, `gap_offset`, `flip_secondary`, a penalty on a load curve, also declared in a step. Agrees with FEBio on four small cases (a rigid arm on a shell patch; an elastic block on an elastic slab) to 9e-13 ([contact.md](contact.md#sticky-contact-penalty-form)) | Augmented Lagrangian; release by `max_traction`; gradients |
| Tie | `tied-node-on-facet`, `tied-elastic` | A suture line, an edge-to-edge stitch, a patch sewn in, a closed cleft | Not built | The sticky interface with the attachment made in the reference state and never released; or a linear constraint between nodes |
| Pull to a surface | `sliding-elastic` with `tension` | Leaflet to an imaged surface | On `main`, against a fixed rigid surface, with candidates from a `wp.Mesh` of the target ([shape_enforcement.md](shape_enforcement.md)) | A moving target |
| Frictional sliding | `sliding-elastic` with friction | Device against tissue | Not built; reserved in the contact note | After the above |

**What `sticky` is in FEBio** (`FEStickyInterface.cpp`). Node on facet. Each primary node (here a node of the clip arm, moved by `gap_offset` along its normal, which stands in for half the leaflet thickness) is projected onto the secondary surface by a closest point projection. A node that is not attached attaches when it has passed through the surface, measured along the secondary normal (reversed by `flip_secondary`), by more than minus `snap_tol` (zero here, so on crossing), and only while the penalty is not zero, so the load curve on the penalty is also the switch. The test is made in every update, so a node can attach in the middle of the iterations of a step. From then on its facet and its coordinates on the facet are fixed, and the traction is the penalty times the whole gap vector, not only its normal part: the node follows that material point of the leaflet. The force is that traction times the reference area of the primary surface that belongs to the node (the primary facets are integrated at their nodes), so the penalty is a stiffness per area and the result depends on the mesh of the arm, not of the leaflet. With `max_traction` above zero a node detaches when the normal traction exceeds it. Augmented Lagrangian is optional.

Three details of the source matter for a match and are not obvious from the manual. The projection has no search radius (`search_tolerance` is the tolerance of the projection on a facet, not a distance), so a node that is on the far side of the surface attaches however far away it is. The normal used for `gap_offset` is the nodal normal of the primary surface as computed when the surface is initialized (`FESurface::Init`); the interface does not recompute it, so the offset does not turn with an arm that rotates. This is confirmed by a run: on the small grasp cases the arm turns by 30 degrees, and FEBio 4.13.0 agrees to 6e-13 with the offset along the reference normal (and differs by more than 1e-2 without the offset). Whether it is intended is question 15 of [deviations.md](deviations.md). And the plot variables `contact gap` and `contact pressure` are zero on a sticky surface whatever it does (it does not fill the data they read); `contact traction` is the one it supports.

**What that means here.**

- It is a term with a small history: per primary node, attached or not, the facet, two coordinates. Between attachment events it is a set of linear springs between a point of a facet and a node, with a constant tangent in the fixed pattern of those nodes, exact, and smooth. The contact potential has no such state.
- The point a node attaches to is decided in the update after an iterate, so it depends on the path of the Newton iterations and not only on the converged states: to reproduce FEBio's attachment points its iterates must be reproduced ([contact.md](contact.md#sticky-contact-penalty-form); [deviations.md](deviations.md), row 8e).
- Attachment is an event, as the change of a contact pair is. For gradients it is held as found in the forward run (decision S3 of [sensitivity.md](sensitivity.md)), and the State must carry it for the reverse sweep. That is not built: the adjoint refuses a system with a sticky term (piece 9).
- The same term with the attachment made at time zero and never released is a tied interface. One piece of code can serve the clip and a suture line (decision W3).

### 4.1 The same contacts read from FEBio's source and its test suite

Added in v0.3. The two open inputs are a narrow sample, so the interfaces were read in FEBio's source (`e4df3f8`) and every input of FEBio's test suite (`986005f`, 549 inputs, 92 with contact) was passed through the coverage report.

**One mechanism, four interfaces.** Sticky, the two tied interfaces and the stick state of `sliding-elastic` are the same force: a spring of stiffness penalty times area between a point of the primary surface and a material point of the secondary surface that is held once chosen, acting on the whole gap vector. They differ in where the points are, when the anchor is chosen and when it is let go.

| Interface | Points on the primary | Anchor found by | Anchor chosen | Released | Gap held at | Area in the force |
| --- | --- | --- | --- | --- | --- | --- |
| `sticky` (`FEStickyInterface`) | Nodes | Closest point, no search radius | When the node crosses the surface (`snap_tol`), while the penalty is not zero | When the normal traction exceeds `max_traction`, if that is above zero | Zero (after `gap_offset`) | Reference, per node |
| `tied-node-on-facet` (`FETiedInterface`) | Nodes | Closest point, within `max_distance` if given | At activation | Never | Zero, or the shell offset; `node_reloc` moves the node onto the surface first | Reference, per node |
| `tied-elastic` (`FETiedElasticInterface`) | Integration points of the facets | A ray along the primary normal, within `search_radius` | At activation | Never | The gap found at activation: the initial separation is kept, not closed | Current, per integration point |
| `sliding-elastic`, stick (`FESlidingElasticInterface`, `fric_coeff` above zero) | Integration points | The same ray | The projection of the previous converged step | When the tangential traction exceeds `fric_coeff` times the normal one (slip), or the normal traction becomes tensile unless `tension` is 1 | Zero (after `offset`) | Current, per integration point |

`tied-node-on-facet` also offers Lagrange multipliers as unknowns; `tied-elastic` and `sliding-elastic` offer two passes and a penalty scaled per facet (`auto_penalty`: the stiffness of the element under the facet along its normal, times facet area over element volume, from `FEContactInterface::AutoPenalty`). `tied-facet-on-facet` is registered but no suite input uses it.

For a repair this reads as: a suture line or an edge-to-edge stitch between edges that are brought together is `tied-node-on-facet` or `sticky` (gap driven to zero); two surfaces held at the distance they have when tied is `tied-elastic`; a grasp that can slip is `sliding-elastic` with friction and `tension`. So decision W3 can be wider than proposed: one anchored-point term with a rule for when the anchor is chosen and released, on nodes first and on integration points after, and friction as the release rule of that term and not a separate formulation.

**What the suite uses.**

| Interface | Suite inputs | Notes |
| --- | --- | --- |
| `sliding-elastic` | 34 (40 interfaces) | 5 with friction, 6 with `tension`, 27 with `auto_penalty`, 15 with two passes, 7 with augmented Lagrangian |
| `sliding-node-on-facet`, `sliding-facet-on-facet` | 22, 13 | The older sliding interfaces; not used by the open valve inputs |
| `tied-elastic` | 6 | 2 with fluid, 2 with shells on solids, 2 with a rigid part and two steps |
| `sticky` | 3 (`co42`, `sh30`, `sh31`) | All with `max_traction` and `snap_tol`, so they test release as well as attachment |
| `tied-node-on-facet` | 1 (`co26`) | |
| `contact potential` | 1 (`co62`) | Reproduced on `main` |

In the open model repository copies here, project 137 uses `sliding-elastic` (penalty, one pass, `tension` 1, no friction, a fixed rigid target, penalty on a load curve) and project 134 uses `contact potential` and `sticky`.

**Suite inputs where the interface is the only thing missing.** These are the references to build against, in place of generated cases where one exists.

| Interface | Input | Size | What it adds |
| --- | --- | --- | --- |
| `tied-node-on-facet` | `co26` | 91 nodes, hex8, 10 steps | Penalty form. The smallest first case of the anchored-point term |
| `sliding-elastic`, no friction | `co07`, `co41` | 1,980 and 1,170 nodes, hex8 | Two deformable bodies, two passes, `auto_penalty`; two interfaces in one input |
| `sliding-elastic`, no friction, shells | `co51` | 1,177 nodes, quad4, 5,000 steps | Shell against shell, two passes, `auto_penalty` |
| `sliding-elastic` with friction | `co47`, `co48`, `co44` | hex8 | Stick and slip; penalty and augmented Lagrangian |

**What the others wait for.** A rigid body is declared in 123 of the 549 suite inputs and is the most common reason a contact input is refused: all three sticky inputs, both solid tied-elastic inputs (`co52`, `co53`, which also have two steps) and the sliding-elastic inputs against a rigid part (`co34`, `sh28`) need it. In `co42` the rigid body has free components (x and the rotation about y), so it is an unknown and not moving geometry: the suite's sticky inputs need piece 8, not piece 5. The shell inputs `sh17` to `sh27`, `sh30` and `sh31` need a shell attached to solid elements; several need hex20 and quad8.

**Against what is built.** The `sliding-elastic` term on `main` ([shape_enforcement.md](shape_enforcement.md)) covers the case project 137 uses: penalty, one pass, `tension` 1, no friction, a fixed rigid target. The suite's inputs need what it leaves out: a deformable secondary surface (forces on its nodes, and the tangent that couples the two surfaces), two passes, `auto_penalty`, the release of a point in tension when `tension` is 0, and then friction.

### 4.2 What the published repairs use

Added in v0.4, from the methods of Aslan et al. (arXiv:2509.22865v1; the journal version, doi:10.1007/s10439-025-03959-w, was not opened and should be checked for differences). The paper simulates four repairs on the two valves of project 134. It names two contact interfaces and no others: no tied interface, no `sliding-elastic`, no friction, no augmented Lagrangian in contact.

| Repair | Contact | What moves the device or the tissue | Steps |
| --- | --- | --- | --- |
| Edge-to-edge clip (four clip sizes), prolapse model | `contact potential` between the leaflets (`kc` 2, `p` 4, `R_in` 0.2, `R_out` 0.5, `w_tol` 0.6). `sticky` between each arm and a leaflet: penalty 1000 on a load curve that rises just after the start of the closing step, `gap_offset` 0.2, `flip_secondary` 1, penalty form | Three rigid bodies. All components fixed but the rotation of each arm about x, which is prescribed (70 degrees) | 1: pressure, arms open. 2: valve opens, leaflets pass between the arms. 3: arms close, sticky on. 4: the prescribed rotations and the fixed components are released (`rigid_force` and `rigid_moment` with the TARGET load type, ramped to zero), the arms are joined to the base by `rigid lock` connectors (penalties 100, `auto_penalty`), and pressure is applied again with the clip free to move with the valve |
| Staged capture (one leaflet, then the other), both models | The same, with the sticky interface of the anterior arm on first and that of the posterior arm on in a later step | As above, with one more step that moves the clip to a new place under pressure | One more than above |
| Band annuloplasty | None beyond the leaflets | A displacement prescribed on selected annulus nodes, one value per node, computed by a script from the reduction wanted (5 to 30 percent) | Reduction, then pressure. The held per-node displacement is checked on a small case (below) |
| Suture annuloplasty | None beyond the leaflets | A displacement prescribed on the end node of the suture toward its start node, stopping 0.4 short; "a linear constraint boundary condition" that keeps the distance between adjacent annulus nodes, whose FEBio form the paper does not give (below) | Reduction, then pressure |
| Clip with band, dilated model | As for the clip | Both | Not given in detail |

It also tests an annulus held by radial linear springs (0.15 to 0.5 N/mm) against a pinned one, finds the difference negligible and uses the pinned one. It reports the 95th percentile of first principal strain and stress, the regurgitant orifice area (by a shrink-wrap and ray casting on the result), and the contact area (elements with a contact traction that is not zero). It does not report chord forces or forces on the clip.

**What this changes.**

- The contact a published repair needs is the contact potential, which is on `main`, and `sticky` in its simplest form: penalty, attach on crossing, no release. Tied and `sliding-elastic` contact are not used by these repairs; they stay worth building for the suite and for project 137, but they are not on the path to replicating this paper.
- The clip is free in its last step. The agreement of decision W1 covers steps 1 to 3 only; step 4 needs rigid bodies as unknowns, a lock connector and loads on a rigid body ramped to a target (piece 8). The paper calls the release essential and uses a clip that stays fixed only as a comparison.
- Every repair is a sequence of steps. Several steps with activation by step (piece 4) is needed by all of them, annuloplasty included; it is built ([steps.md](steps.md)), ahead of the rigid parts.
- The two annuloplasties need no new contact: a prescribed displacement per node from a map (on `main`) and, for the suture, a linear constraint between nodes, which is not written.
- `Dilation_Mitral.feb` as published is step 1 of the clip procedure, pressure with the arms opening, which is why its clip never touches the leaflets (section 3). The other steps, the three other clip sizes and the two annuloplasties are not in the copy of project 134 here; decision W2 should ask for them.
- The outputs to match are the 95th percentile of `E1` and `s1`, the contact area as the paper defines it, and the orifice area; these join decision W5.

**The suture, read before it is built (November 29, 2026).** The paper's section 2.2.3 says three things: a displacement is applied to the ending suture node toward the starting node, stopping 0.4 mm short; the nodes between the two move passively; and "a linear constraint boundary condition" keeps the distance between adjacent annulus nodes unchanged. Its abstract speaks of "discrete nodal constraints". It does not give the FEBio type, and the input is not in the open copy of project 134, so what follows is what FEBio offers under those words, from its source at `e4df3f8` and the suite at `986005f`. It is our reading, to be corrected by the authors' file.

| FEBio feature | Declared as | What it enforces | How | Suite inputs |
| --- | --- | --- | --- | --- |
| Linear constraint, boundary condition (`FELinearConstraint`, `FECore/FELinearConstraint.cpp:49`) | `<bc type="linear constraint">` in `Boundary`: a parent `node` and `dof`, an `offset`, and `child_dof` entries with `node`, `dof`, `value` | u_parent = offset + sum of value x u_child, one component per condition | Elimination. The parent component is marked fixed so that it gets no equation (`FELinearConstraint::Activate`, line 238), and `FELinearConstraintManager` distributes its residual and stiffness to the children (`AssembleResidual`, `AssembleStiffness`, lines 367 and 408 of `FECore/FELinearConstraintManager.cpp`), adds their entries to the matrix profile (`BuildMatrixProfile`, line 138, called from `FESolver.cpp:313`) and writes the parent's value after each update (`Update`, line 534). A parent may not be a child of another active constraint (`Activate`, line 325) | `mi04`, `mi05`, `mi37` (8 to 12 nodes) |
| Linear constraint set (`FELinearConstraintSet`, `FECore/FEAugLagLinearConstraint.cpp:93`) | `<constraint type="linear constraint">` in `Constraints`, with `laugon`, `penalty`, `tol`, `rhs`, and `linear_constraint` entries of `<node id bc>coefficient</node>` | sum of coefficient x u = rhs | A force and stiffness term: penalty, augmented Lagrangian or Lagrange multipliers (`LoadVector`, `StiffnessMatrix`, `Augment`) | `mi01` (14 nodes), `mi19` |
| Node distance (`FEDistanceConstraint`, `FEBioMech/FEDistanceConstraint.cpp:37`) | `<constraint type="node distance">` in `Constraints`: two nodes, `penalty`, `target`, `relative` | The distance between two nodes equals a target, or its initial value plus the target | A penalty or augmented Lagrangian force along the line between the nodes (`LoadVector`, line 109). Not linear in the displacements | `nl01` |

What follows from it:

- A distance between two nodes is not a linear function of their displacements, so "a linear constraint that keeps the distance" cannot be both in general. Either the constraint is linear and keeps more than the distance (u of one node equal to u of its neighbor, per component, keeps the whole vector between them), or it keeps the distance and is FEBio's `node distance`, which is not linear and is not a boundary condition.
- The first reading has a limit in FEBio: a chain in which each node is the parent of the next is refused (a parent may not be a child). A run of nodes tied to one common child would move as a rigid translation, which is not a cinch.
- So the form cannot be settled from the paper and FEBio's source. This is the finding so far, and its conclusion is left open until the suture input has been read (decision W2). The linear constraint and the suture run are not started before that.
- None of the three runs here. The first is route A of [constraints.md](constraints.md), section 7, in FEBio's own form; the second and third are terms (route B is FEBio's form for them) and are declared in a `Constraints` section, which the coverage report refuses inside a step. No constraint code was written.
- If the answer is prescribed displacements only (the caption of the paper's figure 3 says both techniques were implemented through displacement-based boundary conditions on annular nodes, and its discussion speaks of node-based displacements), the suture needs nothing beyond what the band uses.

**What the band's steps need, checked on a small case (November 29, 2026).** A displacement with one value per node, applied in a first step and held through the next, runs here and agrees with FEBio 4.13.0 on CPU and on a GPU: `sh_two_step_held_map` of `references/small_problems` ([steps.md](steps.md), section 12; `tests/test_two_step_held_map.py`). Two points came out of it that the paper does not state:

- The hold is a prescribed condition at the top level whose load curve rises over the first step and is constant after. A condition declared inside the first step is released when the step ends.
- On shells the back face must move with the front face. The closure input fixes the shell displacement of the annulus (`zero shell displacement`). FEBio's director is D0 + u - su (`FESSIShellDomain.cpp`), so a node whose front face is moved by several millimeters while its back face stays fixed has a director sheared by that much, against a thickness of 0.396. Prescribing the back face from the same maps keeps the director as a clamped annulus that translates. Whether the authors do this, or free the back face, is a question for them (decision W2).

No band or suture input is in this repository: the authors' inputs are not in the open copy of project 134 (decision W2).

## 5. What else a repair workflow needs

Beyond contact. The first column is what a user does; the list is a reading of the published setups and should be corrected by the people who run them.

| Operation | What it asks of the code | State |
| --- | --- | --- |
| Run a repair, then load the valve | Several steps, with loads, boundary conditions and interfaces switched by step (package W9 of [work_plan.md](work_plan.md)); the state at the end of one run as the start of another | Several steps run in sequence, with boundary conditions, loads and a `contact potential` switched by step ([steps.md](steps.md)). Not built: a static step after a dynamic one, rigid conditions by step other than fixed and prescribed components (which are read, section 3), initial conditions by step, and the state at the end of one run as the start of another |
| Place and close a clip | Rigid parts with prescribed motion, sticky contact, the second contact potential | Section 3 |
| Move the annulus (a ring, or motion over the cycle) or the papillary tips | Prescribed displacement with one value per node from a map, on a load curve | On `main` (`NodeData` maps), compared with FEBio |
| Replace, shorten or add a chord | Springs and trusses with rest length, area and force curve as parameters | On `main`, with gradients of the closure with respect to every chord |
| Sew an edge to an edge, close a cleft, sew in a patch | A tie between two edges or surfaces; a region with its own material and thickness | Tie not built; regions and per-element thickness are read |
| Remove part of a leaflet | A changed mesh. Nothing in the solver | Through the model and the exchange with 3D Slicer |
| Report what a surgeon reads | Coaptation area and height per region, chord forces, leaflet stress and strain, a measure of the remaining gap | Contact area and smooth measures exist, and the plot and log variables of section 2 are written since November 29 (per-region `s1` and `E1` among the log rows); coaptation height and a measure of the remaining gap do not |
| Ask what to change | Gradients through the repair: through attachment events, several steps, and with respect to where a clip or a suture is placed | Gradients through a dynamic step series with self-contact exist, also across the boundary between analysis steps. The rest is open, and position of a clip is a design variable no term exposes yet |

## 6. A proposed order

Each row is one package with its own tests and note entry, in the manner of the contact plan. Rows 1 to 4 make the closure input complete and serve every later input; rows 5 to 9 are the clip.

| # | Piece | Package | Checked against |
| --- | --- | --- | --- |
| 1 | The outputs of the closure input: `contact gap`, `contact pressure`, `discrete element force`, `Lagrange strain`, `shell thickness`, `relative volume`, reaction forces; log file rows. **Built November 29** ([output.md](output.md)) | `output/`, `results.py`, producers per term (W7) | FEBio's plot file and log files for a small case with the closure's Output section, and FEBio's log files of the closure |
| 2 | The closure as a kept comparison: FEBio with Pardiso run once and stored; a full-tier test on a GPU; times for the host solve, cuDSS and FEBio side by side | verification | Itself |
| 3 | Parameters on a load curve for the terms that lack it (`kc`, mass damping `C`), as a value array times a factor, with gradients | `contact`, `loads` | Built: `bk_contact_potential_ramped_kc` and `bk_mass_damping_ramped` against FEBio, and the gradient checks (`tests/test_parameter_load_curves.py`) |
| 4 | Several steps and activation by step, for loads, boundary conditions and interfaces | `analysis` (W9) | Built: suite `ms01`, `ms02`, `ms03`, `ms05`, and `bk_two_step_contact`, which adds an interface in step 2, against FEBio (`tests/test_steps.py`) |
| 5 | Rigid parts as moving geometry: a body whose six components are fixed or prescribed is taken out of the unknowns and moved by its prescribed motion; contact points on its surface | `constraints`, `contact` | A small case: a rigid block pushed into a shell patch by the contact potential, against FEBio. The motion itself: the three parts of `Dilation_Mitral.feb` against FEBio's plot file (rigid to 1e-6, section 7). **The motion is built (November 29)**: four small cases against FEBio (`tests/test_rigid_moved.py`; [constraints.md](constraints.md), section 6), and the prescribed motion of the three clip parts against FEBio's plot file of `Dilation_Mitral.feb` (section 7). Contact points on the surface of a moved body are not yet compared with FEBio |
| 6 | `sticky`, penalty form, with its attachment state; the tied interface as the same term | `contact` | Suite problems with `sticky` and tied interfaces where their other features run; a small grasp case against FEBio, with a rotating rigid primary so that the `gap_offset` normal is tested. The clip input does not test this piece (section 3). **`sticky` is built (November 29)**: `st_grasp_tri3`, `st_grasp_quad4`, `st_grasp_in_step` and `st_block_on_slab` (a deformable primary on a solid face) against FEBio 4.13.0, on CPU and a GPU (`tests/test_sticky.py`). None of the suite's three sticky inputs can run yet (each has a rigid body with free components and releases by `max_traction`). The tied interface is not started |
| 7 | The clip input, first stage, with the joints replaced by the motion they prescribe | verification | FEBio's run of `Dilation_Mitral.feb`. Since the clip does not act on the leaflets in that run, the leaflet result needs only pieces 1 and 3, an interface declared in the step (the part of piece 4 this file uses), the motion of piece 5, and the attachment test of piece 6 finding nothing; it can be reached before the forces of pieces 5 and 6 are trusted. **Run and compared (November 29)**, section 7: nothing attaches, as in FEBio; `s1` and `E1` per region within about 1 percent; `examples/valve/mitral_clip_first_stage.py` |
| 8 | Rigid bodies as unknowns (six per body), joints | `constraints` | Suite rigid and joint problems. Only if decision W1 says it is needed |
| 9 | Gradients through a grasp | `sensitivity` | Central differences on the small grasp case |

## 7. What was run for this note

`Dilation_Mitral.feb` as published, in FEBio 4.13.0 (`e4df3f8`, MKL Pardiso, 8 threads), on November 28, 2026:

| | |
| --- | --- |
| Outcome | Normal termination at time 0.01 |
| Equations | 43,385 |
| Time steps, equilibrium iterations, stiffness reformations | 118, 1,506, 215 (98 warnings that the largest number of quasi-Newton iterations was reached) |
| Time | 196 s, of which 80 s in the model update, 40 s in the linear solver and 29 s in the stiffness |
| Contact area on the leaflet surface at the end (`surface_data`) | 94.0 |

What the plot file says about the clip (a rigid motion fitted to the nodes of each part in each of the 119 states; the file is in single precision):

| | Base | Posterior arm | Anterior arm |
| --- | --- | --- | --- |
| Largest distance of a node from the fitted rigid motion | 2e-15 | 8e-7 | 8e-7 |
| Displacement in x of the pivot against 2 times the curve | within 1.2e-7 | within 1.2e-7 | within 1.2e-7 |
| Displacement in y and z of the pivot, (0, ±1.55, 0) for the arms | 0 | below 1e-8 | below 1e-8 |
| Rotation | none | about x, +1.22173 at the end | about x, −1.22173 at the end |
| Largest difference from the prescribed angle | | 4.4e-5 rad in the first step, 6.9e-6 in the second, 4.2e-7 or less from the third on | the same |

The log file agrees: the joint reports an angle error of 0.0122 (a whole increment) at the first augmentation of the first step, raises its moment penalty from 5 to 7.6e4, and from the third step on reports about 4e-7 at the first check of every step; the gap of both joints is zero throughout, since the translations are fixed or prescribed. Nearest distances between the arm surfaces and the leaflet are in section 3.

The motion read here from the input, against that plot file (November 29, 2026; no run, the prescribed displacement of every node of the three parts at FEBio's 119 output times): the base agrees to 1.2e-7, the precision of the file, at every state; the two arms to 3.9e-4 in the first state, 6.2e-5 in the second and 3.8e-6 or less after, on displacements up to 8.2. That is the joint's angle error above on a lever of about 9. With the rigid parts read, the coverage report refused this input only for its two `sticky` interfaces; with those built it gives the input as runnable.

So, unlike the closure input, this one has a completed FEBio run to compare with: the plot file and the log files of the seven leaflet regions are kept on the workstation where it was run and are not copied here.

**The input run here, against that FEBio run** (November 29, 2026; `examples/valve/mitral_clip_first_stage.py`; a Quadro RTX 8000, cuDSS, FEBio's form of the contact potential, double precision).

To reproduce it: the input is `Dilation_Mitral.feb` of project 134 of the FEBio model repository (repo.febio.org) and is not stored in this repository. Neither is FEBio's result: a plot file of 139 MB and log data files of 87 MB, which are too large for it. Run FEBio on the input (196 s here), then

```bash
uv run examples/valve/mitral_clip_first_stage.py Dilation_Mitral.feb FOLDER_OF_THE_FEBIO_RUN cuda:0 cudss febio input febio
```

for the Broyden column, and with `newton exact` in place of the last two words for full Newton. cuDSS is optional (nvmath-python and CuPy); without it the example uses the sparse solve on the host, which was not timed on this input. There is no test of this run: it needs the input, a FEBio run of it and, to finish in minutes, a GPU; what the tiers hold of it are the small cases of its pieces.

 Two runs: full Newton with the exact tangent (the default of a run), and the input's Broyden strategy with FEBio's tangent (`nonlinear="input"`, `material_tangent="febio"`). This run is interpolated linearly in time to FEBio's 118 output times; FEBio's plot file is in single precision.

| | Full Newton, exact tangent | Broyden as the input asks, FEBio's tangent | FEBio 4.13.0 |
| --- | --- | --- | --- |
| Outcome | Reaches time 0.01 | Reaches time 0.01 | Normal termination at 0.01 |
| Time steps, iterations | 147, 501 | 149, 1,477 | 118, 1,506 |
| Time | 155 s | 127 s | 196 s (MKL Pardiso, 8 threads) |
| Nodes attached by `Sticky Anterior` (302 arm nodes against 632 leaflet nodes; its penalty is 2,342 in the last time step only) | 0 | 0 | none (section 3) |
| Nodes attached by `Sticky Posterior` (318 against 881; penalty zero throughout) | 0 | 0 | none |
| Rigid parts, largest difference of a node displacement | base 1.2e-7; arms 3.9e-4 in the first output state, 1.7e-4 or less after, on 10.6 (see below the table) | the same | (the joint's angle error, above) |
| Leaflet displacement (largest 22.8), rms difference over rms value: median over the output times, largest, at the end | 4.2e-3, 1.5e-1, 2.3e-3 | 4.7e-3, 1.5e-1, 8.4e-4 | |
| Leaflet stress (largest component 2,148), the same three | 2.6e-2, 1.3e-1, 1.3e-2 | 2.6e-2, 1.4e-1, 5.4e-3 | |
| Contact starts at | 0.00159 | 0.00170 | 0.00167 |
| Contact area on the leaflet surface at the end | 97.9 | 97.5 | 94.0 |

The arms differ by up to 1.7e-4 here and by 3.8e-6 in the paragraph above, and the two numbers measure different things. Above, the motion read from the input is evaluated at FEBio's output times themselves. Here the states of a run are interpolated linearly in time to FEBio's output times, over the same nodes (8.2 above is the largest component of an arm displacement, 10.6 here its largest length): this run takes other time steps than FEBio, and between two of them an arm node moves on an arc, which a straight line misses by about the lever times the square of the angle increment over 8, 10 x 0.012^2 / 8 = 1.9e-4. It is an error of the comparison, not of the motion: at the converged states of a run the nodes are where the input puts them.

The largest differences in time are in the first output states, where the leaflets have barely moved and the two codes take different time steps; they fall as the valve closes.

Per region at the end (time 0.01), from the log data files of the two runs: mean and 95th percentile of `s1` (kPa) and of `E1` over the elements of the region, Broyden run / FEBio, and the rms difference element by element over the rms value for both runs.

| Region | `s1` mean | `s1` 95th | `E1` mean | `E1` 95th | rms `s1`: Broyden, full Newton | rms `E1`: Broyden, full Newton |
| --- | --- | --- | --- | --- | --- | --- |
| all leaflets | 251.18 / 251.08 | 521.30 / 521.13 | 0.2247 / 0.2247 | 0.3282 / 0.3283 | 2.3e-3, 5.5e-3 | 2.0e-3, 4.8e-3 |
| A1 | 281.06 / 281.23 | 466.78 / 466.63 | 0.2430 / 0.2432 | 0.2979 / 0.2979 | 1.2e-3, 1.3e-3 | 1.5e-3, 2.0e-3 |
| A2 | 444.14 / 444.14 | 522.08 / 522.06 | 0.2301 / 0.2302 | 0.2806 / 0.2807 | 3.0e-4, 5.3e-4 | 5.7e-4, 9.6e-4 |
| A3 | 178.65 / 177.67 | 331.27 / 330.51 | 0.2110 / 0.2105 | 0.2627 / 0.2624 | 6.6e-3, 8.3e-3 | 4.4e-3, 4.3e-3 |
| P1 | 129.80 / 129.75 | 359.49 / 359.43 | 0.1973 / 0.1973 | 0.3066 / 0.3065 | 6.1e-4, 9.4e-4 | 2.5e-4, 5.1e-4 |
| P2 | 456.16 / 456.01 | 503.72 / 503.61 | 0.2838 / 0.2838 | 0.3130 / 0.3130 | 5.4e-4, 7.3e-4 | 2.9e-4, 1.1e-3 |
| P3 | 86.72 / 87.01 | 208.50 / 209.14 | 0.1721 / 0.1724 | 0.2356 / 0.2359 | 7.8e-3, 4.1e-2 | 3.2e-3, 1.5e-2 |

How to read it:

- The published measures, the mean and the 95th percentile of `s1` and `E1` per region, agree with FEBio within 0.6 percent in every region with the Broyden run, and within 1.5 percent with full Newton (the largest in P3, the region with the lowest stress, where the two runs here differ from each other by as much as from FEBio). The valve is still moving at time 0.01 under mass damping, so two runs that take different time steps are not expected to agree better than their time integration does.
- The contact area is 4 percent above FEBio's, much as on the closure input (93.9 against 89.7 there; [deviations.md](deviations.md), question 5). The normal test `w_tol` is applied per point pair here and per element pair in FEBio ([deviations.md](deviations.md), row 5); whether that is the whole of the difference was not looked into on this input.
- Nothing attaches, in either run, as in FEBio. So this input shows that the attachment test of the sticky term finds nothing where FEBio's finds nothing, with 302 arm nodes tested against the anterior leaflet in the last time step; it does not test the sticky force. That is tested on the small grasp cases ([contact.md](contact.md#sticky-contact-penalty-form)).
- The second contact potential (leaflet against the posterior arm, declared in the step) runs; whether it adds a force was not looked at separately. In FEBio's run the arm is farther from the leaflet than `R_out` when its `kc` is not zero (section 3).

## 8. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| W1 | Rigid bodies for the clip | (a) Moving geometry: bodies whose motion the input fully prescribes are moved, not solved for; the joints of the clip input reduce to that motion. (b) FEBio's rigid system: six unknowns per body, joints by penalty or augmented Lagrangian. (c) Rigid bodies and joints from Newton, the physics library, coupled through nodal forces (decision S9) | (a) first, and built on November 29 (`constraints/rigid_parts.py`). It covers the open clip input, has no new unknowns and no joint tolerances. Confirmed on FEBio's result (section 7): each part moves rigidly, and each arm follows the prescribed angle to 4.4e-5 rad in the first step and 4.2e-7 from the third on, about the declared center of mass, with the sign reversed (section 3). In this file no load reaches the arms, so the agreement does not yet show that a penalty joint under the load of a grasp stays that close; that is to be measured when a grasp case exists. (b) or (c) when a body must respond to load, as a device does | Steve, Warp team, MJ |
| W2 | Whether the open clip input is the target as published; and the authors' annuloplasty inputs | It stops after the first stage and one of its curves is out of order (section 3). FEBio completes it (section 7). For the annuloplasties (section 4.2): the band and suture `.feb` files and the script that computes the per-node displacements, which would settle the origin, sign and meaning of a in the band function, which nodes are fixed, how the back face of the annulus shells is treated, whether the reduction step is static, and the FEBio type of the suture's constraint | Use the published file as the test of the first stage, against the FEBio run of section 7, knowing that in that stage the clip does not touch the leaflets (section 3): it tests the motion, the load curves and a second closure, not the grasp. Reproduce FEBio's reading of the curve that is out of order, and say so in the deviations list if a sorted reading is ever offered. Ask the authors for the complete procedure with its FEBio results, and whether the order of that curve is intended; until then the grasp is tested on a small generated case | MJ, the input's authors |
| W3 | Sticky and tied contact as one term | (a) One node-on-facet term with an attachment rule; tied is the rule "attached from the start". (b) Two terms, as FEBio has two classes. (c) Wider, from section 4.1: one anchored-point term on nodes or integration points, with the rule for choosing and releasing the anchor as its parameter, so that `tied-elastic` and the stick state of `sliding-elastic` are the same code | (a) first, on suite `co26`, written so that it can grow into (c) | Steve |
| W4 | The form of the grasp used for gradients | FEBio's sticky interface attaches at an event. A smooth alternative would be a potential with an attractive part, in the spirit of the smooth contact tier | FEBio's form first, with the attachment frozen in the reverse sweep; a smooth form only if gradients across the event are found to matter | Jeff, Warp team |
| W5 | Which outputs come first | The plot variables and log rows of section 2 are many | Those the published post-processing reads: per-region `s1` and `E1`, `contact gap`, `contact area`, `discrete element force` | MJ, the lab |
| W6 | Which repairs after the clip | Section 5 lists them without an order | For the lab to rank, with one open or generated input for each | MJ |

## 9. Reserved

- Friction.
- A clip or a device as a deformable body.
- Gradients with respect to where an interface attaches.
- Fluid, and anything of the cycle beyond a pressure on the leaflets.
