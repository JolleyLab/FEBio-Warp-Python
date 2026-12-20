# Constraints: normal displacement, and what masking reserves

First template for discussion, November 26, 2026 (v0.2). Written as a design; what it proposes is built since, as the dated status paragraphs below record, most recent last. Nothing here is settled. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Status, November 28, 2026.** Still design only for constraints. On the loads side, `nodal_load`, `nodal_force` and `mass damping` now exist as templates ([trusses_and_springs.md](trusses_and_springs.md), [dynamics.md](dynamics.md)), and a load written inside the single step of a model is built as a load of the model. The constant body force (`const`, `body force`) exists too ([dynamics.md](dynamics.md)); suite problems `dy01`, `dy02`, `dy17`, `sh10`, `sh32` and `sh34` run with it.

**Status, November 29, 2026.** `normal displacement`, linear constraints and rigid bodies that respond to load are still design only, and the coverage report refuses them. A rigid body whose six components the input fixes or prescribes in every step is moved as geometry since November 29 (`constraints/rigid_parts.py`; [valve_workflow.md](valve_workflow.md), decision W1 (a)): `rigid_displacement`, `rigid_rotation`, and a `rigid revolute joint` with a prescribed rotation where it leaves no other freedom, against FEBio on four small cases (`tests/test_rigid_moved.py`; what the reading refuses is tested in `tests/test_rigid_refusals.py`). FEBio's rules for the rotation of such a body across steps are followed, and the coverage report says where they move a body (a rotation fixed in a step that prescribes another returns to zero; to keep it, all three components are prescribed with `relative`). Three other things of this area were built since the first draft, with shape enforcement and with the analysis steps, and the `constraints/` package now holds them. A prescribed displacement can take one value per node from a scalar `NodeData` map (`constraints/prescribed.py`). FEBio's `slide-line` constraint is a term of a run (`constraints/slide_line.py`; [shape_enforcement.md](shape_enforcement.md)). A rigid body that is fixed in all six components is read as geometry, with its nodes fixed in the field table (`constraints/rigid_parts.py`, `constraints/rigid.py`). With several analysis steps, the conditions of a step act while it runs, and the field table holds one mask per step with the matrix pattern unchanged ([steps.md](steps.md)), which is option (a) of decision B3.

**Status, November 30, 2026.** `normal displacement` is built (`constraints/normal_displacement.py`, `discretization/fields.py`) as section 4 proposes, with `relative` and with `scale` as a parameter that gradients reach, and agrees with FEBio on a generated tube (section 6). `surface_hint` other than 0 and surfaces with six- or seven-node facets are refused. Linear constraints and rigid bodies that respond to load are still design only.

**Status, November 30, 2026 (prescribed deformation).** `prescribed deformation` is built (`constraints/prescribed_deformation.py`): u = scale (F X - X) on the three displacement components of a node set, as `FEBCPrescribedDeformation::GetNodalValues`, laid on the field table as three prescribed displacements with the load curve of `scale`. `relative` and an `F` on a load curve are refused. Section 6 has what it was compared with.

**Status, December 2, 2026 (constraints that are terms).** The linear constraint set and the node distance of FEBio's `Constraints` section are built as terms, with FEBio's augmentation of a converged time step through the hook of a term, and may be declared in a step (section 8). Suite `mi01`, `mi19` and `nl01` run on FEBio's steps and iterations. The linear constraint that is a boundary condition, which FEBio enforces by elimination, shares its mechanism with the rigid bodies ([rigid_bodies.md](rigid_bodies.md), section 5.2) and is the next status.

**Status, December 2, 2026 (rigid wall).** FEBio's `rigid_wall` constraint is built in its penalty form (`constraints/rigid_wall.py`): the nodes of a surface are held on one side of a plane by a force of penalty times gap times the nodal area, along the constant normal, with FEBio's stiffness in Newton and the derivative for the adjoint. `penalty` and `offset` may follow a load curve, so the wall can move. It is a term on node entries and has nothing to do with rigid bodies. Read from `FERigidWallInterface.cpp` at `e4df3f8`; one point is easy to miss: the facets are integrated at their nodes (the base class asks for it), which differs from a Gauss rule on a curved quad4 surface. Suite inputs `co08`, `co10`, `tu03` (static) and `dy03` (a ball falling on a wall, dynamic) take FEBio's time steps and iterations on CPU and on a Tesla P100, with the solution norm within 4e-9, 4e-13, 3e-12 and 2e-11 (`tests/test_rigid_wall.py`). The gradient with respect to `penalty` agrees with central differences. Refused: augmented Lagrangian (not built for the wall), facets other than quad4 and tri3, and a wall declared in a step. The `Constraints` section is otherwise as before.

**Status, December 2, 2026 (rigid bodies with unknowns).** Route A of section 7 is built for rigid bodies, in static steps, as [rigid_bodies.md](rigid_bodies.md) proposes (rigid_bodies.md R1 to R3). A rigid body with a component the input leaves open in some step has two entries in the field table after those of the nodes, its translation and its rotation vector, each component free, fixed or prescribed per step. Its nodes are dependent entries: the system carries their residual and their stiffness blocks to the body after the terms have assembled (`assembly/reduction.py`, checked against the dense product in `tests/test_reduction.py`; the mechanism linear constraints will share). The orientation is a quaternion updated by FEBio's composition of rotation increments through the Cayley transform (`constraints/rigid_system.py`), `rigid_force` and `rigid_moment` are read with `load_type` `LOAD`, and the boundary condition `rigid` ties nodes to such a body. A body with no open component stays on the path of November 29, and a test runs `bk_rigid_lid_moved` and `bk_rigid_lid_top_level` on both paths: the same displacements to round-off. Suite inputs `ri01`, `ri03`, `ri07` and `co42` (the peel input of the sticky contact as published, with its body free) take FEBio's time steps and iterations on CPU and on a Tesla P100, with the solution norm within 2e-12 (`tests/test_rigid_unknowns.py`). In the table of section 6, a body with an open component is no longer refused in a static step. Dynamic steps are built the same day: the mass and inertia of a body from its density (FEBio's rules: one integration point for a tet4, a given `center_of_mass` used as it is), FEBio's update of the angular velocity and acceleration, the inertial force and moment, the rotational mass block, a body force on a rigid part, and the initial accelerations. Two generated cases of a skewed body spun up by moments, `rb_spin` and `rb_spin_from_zero`, agree with FEBio 4.13.0 to 3e-12 with FEBio's iterations in every time step, and suite input `dy05` takes FEBio's counts (`tests/test_rigid_dynamics.py`). Three things of FEBio that are easy to miss are followed, since the iterations depend on them: the stiffness of a time step is formed before its first residual, when the angular momentum is still that of the last state; where the input asks for a symmetric stiffness, the solve sees one triangle of the rotational mass block, which is not symmetric, mirrored (the upper with the skyline build of these references; Pardiso's lower since December 6, rigid_bodies.md, section 17); and the initial angular acceleration is beta dt^2 times the one the moments give. Refused, with the reason: static and dynamic steps in one run with such a body (FEBio gives a rigid body velocities in a static step, which are not built, in either order), such a body in a dynamic step with `alpha_f` below 1 (FEBio takes the arm of the residual and the connector forces at the interpolated configuration, which is not built for a body), rigid materials whose parts share nodes (FEBio merges them into one rigid body, `FERigidSystem::CreateObjects`; here a body is one material, so they are refused, as on `co27` of the suite, which FEBio runs with eleven materials in two bodies), initial velocities of a body, a prescribed rotation beside an open one (an error in FEBio), `FOLLOW` loads (`TARGET` and `relative` loads are built: they read the reaction force and torque of the body, FEBio's `m_Fr` and `m_Mr`, when their step starts, and `bk_rigid_lid_target`, a lid released over a step as the clip procedure releases its clip, agrees with FEBio to 3e-12 with its iterations in every time step), connectors under load, a contact interface other than `sticky` with a surface on such a body (the system carries the stiffness of any contact term to the body, `Reduction.transform`; that is compared with FEBio for `sticky` on `st_grasp_free_arm`, a free arm that grasps a shell patch, to 3e-12 with FEBio's iterations, `tests/test_rigid_contact.py`), nodes of a shell part tied to a body, a rigid shell part, and gradients through a system with such a body.

**Status, December 2, 2026 (the linear constraint by elimination).** FEBio's boundary condition `linear constraint` (`FELinearConstraint`, `FELinearConstraintManager`) is built on the table of dependent entries that the rigid bodies use (`assembly/reduction.py`; route A of section 7), in `constraints/linear_constraints.py`. The parent degree of freedom has no equation; its residual and stiffness are carried to the children with the coefficients; its value is written after every update. Read at `e4df3f8`:

| Point | FEBio | Here |
| --- | --- | --- |
| The parent | Marked fixed, so it gets no equation (`FELinearConstraint::Activate`); the other components of its node keep theirs | A dependent entry whose constrained components follow and whose others stay unknowns; the components are marked `DEPENDENT` |
| Residual and stiffness | R_k += a_k R_parent; a_k K a_l on both sides (`AssembleResidual`, `AssembleStiffness`) | One link per (parent entry, child entry), with the coefficients at (parent component, child component) of its 3 x 3 matrix; the residual is carried by the transpose |
| The parent's value | Written after every update (`Update`) | The table's `spread`, from the hook of the Newton loop |
| A coefficient on a load curve | Read at the current time wherever the manager assembles | The matrices are rewritten at the time being solved |
| The first right-hand side | K times the parent's pending change is moved there only for a nonzero offset. With an offset of zero a parent whose coefficient has changed takes its new value at the first update | The same; a nonzero offset is built since December 4 (section 10) |

Measured against the suite's stored values (FEBio 4.13.0 at `e4df3f8`), on CPU and on `cuda:7` (Tesla P100, cuDSS), with the value of FEBio 4.13.0 in every area: `mi04` (x of three nodes follows x of a fourth) 10 steps and 31 iterations, norm to 3e-14; `mi05` (z of a node is minus x of another) 10 and 50, 6e-13; `mi37` (two coefficients on a load curve) 10 and 49, 4e-12. All three are FEBio's counts. `tests/test_linear_constraints_bc.py`.

Refused by the coverage report, with the reason (a nonzero `offset` was refused until December 4, section 10): a child that is a parent (an error in FEBio too); a child at a node that is a parent in another component, which FEBio accepts and the table, which rules by entry, does not; a constraint declared in a step; a parent that another condition names; degrees of freedom other than the displacement and the shell displacement. A model with both this and a rigid body with unknowns would need the two tables merged, which is not built. Gradients: the table is constant in the displacement, so the reduced tangent is the derivative, but the adjoint does not yet spread its solution to the dependent entries and refuses a system with a table.

**Status, December 4, 2026 (the offset, and a suture on a ring).** The `linear constraint` boundary condition reads a nonzero `offset`, constant or on a load curve, and the `node distance` a `target` on a load curve; both as FEBio does (section 10). Three ways to hold a suture are compared with FEBio on a small ring, to 3e-12 with FEBio's iterations (`tests/test_suture_ring.py`). A `linear constraint` declared in a step is still refused.

**Scope.** The one boundary condition the open TPVR input needs that the run path does not have, `normal displacement`, and a statement of how the masking approach would extend to the constraint types that are reserved.

## 1. Summary

- **`normal displacement` is a prescribed displacement with a direction per node.** It fits the existing mask with no change to the matrix or the solver.
- **The directions are fixed when the condition is activated**, from the reference geometry, as FEBio does.
- **Linear constraints and rigid bodies do not fit masking as it is.** Two routes were outlined for later; both are built since December 2 (section 8, and [rigid_bodies.md](rigid_bodies.md)). Which one is a question already put to Steve in the run path note (point 1), and is not repeated.

## 2. How a constrained component is handled

```mermaid
flowchart LR
    rec["Boundary records<br/>zero displacement<br/>zero shell displacement<br/>prescribed displacement<br/>normal displacement"] --> table["Field table<br/>state per component:<br/>free, fixed, prescribed"]
    rec --> target["Target values per step time<br/>from load curves"]
    table --> mask["Mask<br/>rows and columns zeroed,<br/>unit diagonal"]
    target --> rhs["Right-hand side<br/>first iteration carries the<br/>prescribed increment"]
    mask --> solve["Linear solve<br/>pattern unchanged"]
    rhs --> solve
```

The first three record types existed in the run path when this was written. This note adds the fourth, built since November 30 (the status paragraphs above).

## 3. What FEBio does

From `FEBioMech/FEPrescribedNormalDisplacement.cpp` and `FECore/FEPrescribedBC.cpp` at `e4df3f8`.

| Item | FEBio |
| --- | --- |
| Class | `FEPrescribedNormalDisplacement`, a prescribed surface condition on the `displacement` variable |
| Parameters | `scale` (may follow a load curve), `surface_hint`, `relative` |
| Normals | With `surface_hint` 0: at activation, for each facet and each of its corners, the cross product of the two edges at that corner in the reference configuration is added to the node. The sums are normalized |
| Value | The node's normal times `scale`, for all three components |
| `relative` | The displacement the node had at activation is added to the value |
| State | All three displacement components of every surface node become prescribed |

In TPVR file 3599 there are two, one on each crimping tube, each with `scale` 22 on its own load curve, `surface_hint` 0 and `relative` 1. The tubes are tri3 shells. The condition names the `displacement` variable only, so the tubes' `shell displacement` components are not prescribed by it.

## 4. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| Normals | Computed once on the host when the condition is activated, by FEBio's rule, and stored per node | They do not change during the run. The computation is a short loop over facets |
| Values | The target of a node is its stored normal times the current `scale`, plus the displacement at activation when `relative` is set | The field table already produces target values per step time for prescribed components |
| Mask | The three components are marked prescribed | Nothing else changes: same matrix pattern, same solve |
| `scale` as a parameter | Held in a device array so the target can be differentiated with respect to it | The crimp depth is then available as a design variable. The adjoint already gives the sensitivity to a prescribed displacement |
| `surface_hint` other than 0 | Refused by the coverage report | The open inputs use 0 |

**As built (November 30, 2026).**

- **Normals.** `nodal_normals` follows `FEPrescribedNormalDisplacement::Activate` for tri3 and quad4 facets: at every corner of every facet, the cross product of the edge to the next corner with the edge to the corner before is added to the node, and the sums are normalized. A node therefore weights its facets by the size of those corner vectors. They are computed when the field table is built, since they are those of the reference configuration.
- **Values.** The condition becomes three prescribed displacements, one per component, in the field table. The value at a node is the component of its normal, times `scale`, times the load curve of `scale`. No new mask and no new solver path.
- **`scale` is a parameter.** It is held by the field table as an array of one number, which the `System` makes a device array and lists in `System.parameters()` as `"<condition name>.scale"`. It does not appear in the residual: it moves the prescribed components u_p, and through them the free ones. With lambda the adjoint solution, dJ/du_p = (direct part) + lambda . dR/du_p, and the second part is the gradient the reverse pass of the residual already gives the displacement. `FieldTable.prescribed_parameter_gradients` contracts that with the derivative of the targets. It is wired into the adjoint of one state (`sensitivity/adjoint.py`) and into the sweep over the time steps of a dynamic run (`sensitivity/over_steps.py`), and checked against central differences in both. The forward sensitivities (`sensitivity/forward.py`) difference the residual at fixed displacements, which does not see such a parameter: they leave it out of `unit_directions` and refuse a direction that moves it.
- **`relative`.** FEBio keeps the value of each component at activation (`FEPrescribedSurface::Activate`, `m_rval`) and adds it to the target. Here `FieldTable.activate`, called by `run` when a step starts, stores the displacement of the components of a condition the step declares. A condition at the top level is activated at time zero, where the displacement is zero. This was built for `normal displacement` first. Since December 5, 2026 it is built for `prescribed displacement` and `prescribed shell displacement` too (`relative` on `prescribed rotation` is still refused): the hold a valve repair writes, an edge moved in one step by conditions declared in it and held, front and back face, in the next by conditions with `relative` 1 and value zero, agrees with FEBio 4.13.0 on `sh_relative_hold_ring_*` (static, dynamic, a non-zero value added to the offset, and such conditions at the top level; `tests/test_relative_hold.py`). Its target depends on the state the step starts from. Since December 6, 2026 the sweep over the run (`over_steps.run_gradient`) follows that: what the states of the step pass to the condition's components is passed back to that state (`tests/test_relative_gradient.py`: a two-step block and the tube of `bk_normal_displacement_tube`, static and dynamic, and a beam segment on a facet moved on by such conditions, against differences of whole runs). The adjoint of one state still refuses such a run, and points to the sweep.
- **Order of activation.** The condition writes "prescribed" to the three displacement components of its nodes when it is activated and "open" when its step ends, as a prescribed displacement does (`model/activity.py`).

**Alternative considered.** Constrain only the normal component and leave the tangential components free. That is a different condition from FEBio's, which prescribes all three components along a fixed direction.

## 5. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| B1 | Linear constraints and rigid bodies with masking | Routes A and B of section 7 | None yet. Point 1 of the run path note asks Steve whether numbering by (node, variable) loses anything these need | Steve |
| B2 | Prescribed values as parameters | (a) Constants from load curves. (b) Device arrays that carry gradients | (b), built for the `scale` of `normal displacement` (section 4, as built); the value of a `prescribed displacement` is still (a). The adjoint solution already gives the sensitivity to a prescribed displacement, so the crimp depth and similar values become design variables at no extra solve | Warp team |
| B3 | When boundary conditions change between steps | (a) Rebuild the masks, keep the matrix pattern. (b) Renumber | (a), which is why masking was chosen. Built as (a) ([steps.md](steps.md)); still open | Steve |
| B4 | The rotation of a rigid body across steps | FEBio's rules as they are (a fixed rotation is zero in a step that prescribes another; `relative` on all three keeps the vector and adds to it). Or, in addition, an argument of a run that composes a step's prescribed rotation with the body's orientation when the step starts, which FEBio's prescribed rotations cannot express | FEBio's rules, built. No addition for now: the published clip turns its arms by joints, whose rotation FEBio composes already, so nothing in hand needs it. Question 14 of [open_questions.md](open_questions.md) asks whether the return to zero is intended | Steve, MJ |

## 6. Verification

FEBio test suite first (commit `986005f`).

| Input | Source | What it exercises |
| --- | --- | --- |
| Fixed and prescribed displacements | Suite, throughout | Already exercised by the run path cases |
| `ma49` | Suite | The only suite problem with `normal displacement`. It uses the `Shenoy` material, which is not planned, so it cannot be run as is |
| `bk_normal_displacement_tube` | `references/small_problems`, generated (November 30, 2026) | A neo-Hookean tube of 24 hex8 with an elliptic section, so that the nodal normals are not radial and the weighting of facets matters. Two static steps, each declaring a `normal displacement` on the outer surface on a load curve; the second has `relative` 1 and presses further from where the first left the surface. Displacement and reaction force of every node and stress of every element at every state agree with FEBio 4.13.0 (`e4df3f8`) to 3e-12, 4e-12 and 2e-12 of the largest value, on CPU and on a GPU (the test's tolerance is 1e-8; FEBio's log has 12 digits). `tests/test_normal_displacement.py`, which also has the normals on a flat patch and a cylinder with quad4 and tri3 facets, the values, `relative` on and off, and the gradient checks |
| A tube of tri3 shells driven this way | To add with the tri3 shell | The condition on shell nodes, whose `shell displacement` it does not prescribe |

**Prescribed deformation (built November 30).** No new reference was needed. The material point inputs `mp_*` (twelve then; twenty-two since December 1) of `references/small_problems` are one hex8 with all eight nodes under this condition and FEBio's stress stored at every state. Until now they were compared with the material laws evaluated on their own; `tests/test_prescribed_deformation.py` runs the nine with a coupled material through the run path, from the file to the stress of the element, and the stress agrees with FEBio's log to 1e-9 of the largest value at every state (measured between 3e-12 and 3e-9; the log has 12 digits). The three uncoupled Holzapfel-Gasser-Ogden ones wait for the three-field element and nothing else.

`bk_ring_in_tube` (a tube under this condition closing on a ring through a contact potential, with the ring's modulus on a load curve) now passes the coverage report and runs through the crimp, the hold and the modulus step: with FEBio's form of the contact law, the displacement of the logged node and the reaction on the symmetry plane agree with FEBio to 3e-11 through t = 1.5, which the same test holds. It stops in the first time step of the opening. What it needs is one thing: in the first iteration of a time step FEBio moves K times the prescribed increment to the right-hand side, with the contact stiffness in K, and here the blocks of the contact potential are in a matrix of their own that `System.apply_tangent` does not read (`ContactPotentialInRun` has no `apply_own_tangent`, which sticky contact has). While the tube closes, the residual of the next iterations makes up for it; when it opens, the ring is not told that the tube has moved and the step is rejected. Not built here.

**Rigid bodies moved by the input (built November 29).** Four generated cases against FEBio 4.13.0 (`tests/test_rigid_moved.py`): `bk_rigid_lid_moved` (four static steps), `bk_rigid_lid_top_level` (conditions of the model beside those of two steps), `bk_rigid_lid_dynamic` (an implicit dynamic step) and `bk_rigid_lid_joint` (a revolute joint with a prescribed rotation). Displacement of every node and stress of the elastic elements agree to 1.0e-10, 2.3e-12, 2.6e-12 and 4.7e-8 (the joint's tolerance), with FEBio's iterations per step to within one.

Which condition holds a component of a body in which step is FEBio's order of activation (`RigidBC.cpp`), replayed in `rigid_motions`. The combinations across a step boundary, each run in FEBio 4.13.0 on November 29 for a translation (x) and for a rotation (Rw), every other component fixed by a condition of the model. "Runs" means the lid's motion here is FEBio's to round-off in that run; the runs that are not stored cases were made once and are not kept.

| Conditions on the component | FEBio | Here | Backed by |
| --- | --- | --- | --- |
| Prescribed by the model, through both steps | Follows the curve | Runs | The run; `bk_rigid_lid_moved` for conditions of steps |
| Prescribed by the model with `relative` | Translation: the reference is taken once, at the start of the run. Rotation: an error unless all three rotations are `relative` | Runs; the rotation is refused with FEBio's reason | `bk_rigid_lid_top_level`; the run |
| Prescribed in step 1, fixed by a condition of step 2 | Kept | Runs | `bk_rigid_lid_moved` (steps 1 and 2), `bk_rigid_lid_top_level` |
| Prescribed in step 1, prescribed with `relative` in step 2 | Translation: continues from where it is. Rotation: an error unless all three are `relative`, and then the increments add to the rotation vector | Runs; refused in the error case | `bk_rigid_lid_moved` (steps 2 and 4) |
| Prescribed in step 1, prescribed without `relative` in step 2 | The value of the second curve, from zero | Runs | The run; `bk_rigid_lid_moved` (step 3) for a rotation |
| Fixed by the model, prescribed in step 1, nothing in step 2 | Open in step 2: the lid springs back to zero | Refused: the component is open | The run; the refusal is tested |
| Fixed by the model, prescribed in step 1, fixed by a condition of step 2 | Kept | Runs | `bk_rigid_lid_top_level` |
| Prescribed by the model, and fixed by a condition of step 1 | The fixed condition does nothing; the model's condition goes on | Runs | The run |
| Prescribed by the model, and prescribed by a condition of step 1 | The step's value in step 1; open in step 2 | Refused: the component is open in step 2 | The run; the refusal is tested |
| Fixed by the model, and fixed by a condition of step 1 | By the source, open in step 2 (`FERigidFixedBCNew::Deactivate` opens a fixed component). The run cannot tell: nothing loads the lid there | Refused: the component is open in step 2 | FEBio's source only |
| A step that prescribes one rotation and fixes another | The fixed one is zero in that step, whatever it was | Runs; the coverage report names the step | `bk_rigid_lid_moved` (step 3) |
| A revolute joint with a prescribed rotation on a component that is also fixed | The joint does not turn it and stays away from its angle | Runs: the body is fixed | The run; tested |
| A fixed nodal condition on nodes of the body | No effect: the same result with and without it | Runs; the coverage report says so | The run; tested |
| A prescribed nodal condition on nodes of the body | An error at initialization ("Rigid nodes cannot be prescribed") | Refused with that reason | The run; tested |

Not compared with FEBio, and said so by the coverage report where it applies: a contact potential with a surface on a body the input moves (its points follow the body; a case is planned with the sticky contact, which has such cases). A moved rigid part of tet4 in a dynamic step takes the same path as the hex8 part of `bk_rigid_lid_dynamic` (a rigid part has no element mass) and has no case of its own.

**Nodes tied to a body** (added November 30). FEBio's boundary condition `rigid` (`FERigidNodeSet`) makes the nodes of a node set nodes of a rigid body `rb`: they follow it like the nodes of its own parts. It is read for a body that is fixed or moved by the input, declared in the model: the tied nodes are fixed or prescribed with the body's nodes (`rigid_parts.tied_nodes`), and a nodal condition on them is treated as on any node of the body. Since then it is also read for a body with unknowns, and declared in a step ([rigid_bodies.md, section 18](rigid_bodies.md)). Refused with the reason: nodes of a shell part, whose shell displacements FEBio clamps (`clamp_shells`); a node set or a body that is not found. Compared with FEBio 4.13.0 on the stored case `bk_rigid_tied_nodes` (the upper face of an elastic block tied to a body beside it that is moved in x and turned about z: displacement 1.8e-12, stress 6.4e-13, FEBio's iterations), and on `co42` of the suite with its pulling body held ([contact.md](contact.md#sticky-contact-penalty-form)), where 16 nodes of the strip are tied to the body that lifts it: FEBio's time steps and iterations, displacements to 5e-12. Tested alone in `tests/test_rigid_moved.py`.

The first right-hand side of a time step takes K times the increment of the prescribed components, as FEBio's does. For the nodes of a moved body FEBio takes that increment linear in the rotation increment (`FERigidSolver::RigidStiffnessSolid`), while the nodes themselves move by the rotation; `FieldTable.rigid_first_increments` does the same, and the iteration counts are then FEBio's. Sticky contact depends on it for more than counts: the point a node attaches to is decided at an iterate ([contact.md](contact.md#sticky-contact-penalty-form)).

What the reading refuses, each with a test of its own (`tests/test_rigid_refusals.py`), none compared with FEBio: a prescribed condition whose `dof` or value is not read (a value given as an expression among them); the `rigid_bc` types `rigid_rotation_vector` and `rigid_euler_angles`; a connector other than a revolute joint with a prescribed rotation; a joint whose axis is not x, y or z in the positive sense (FEBio runs a joint about a negative axis, which turns the other way; the sign is not read here, so such an input is refused, not run); a joint to something that is not a rigid body; any other entry of a `Rigid` section (`rigid_load`, `rigid_ic`); a rigid shell part that moves; a body that turns without a `center_of_mass` and whose parts are not tet4 or hex8, or have no positive volume; a joint to a body the input does not set, or one that a joint places, or with a rotation about another axis prescribed on either body. The centroid of a tet4 body is checked against a closed form there (a cube of five tetrahedra with a skewed pyramid on top), since the stored inputs are hex8.

Gradients. The nodes of a moved body are prescribed entries, and the adjoint treats them as it treats every prescribed entry. The gradient of a displacement of the elastic block with respect to its material parameters agrees with central differences of the whole run on the four stored cases (static steps, a dynamic step and the joint; same file). The values of the rigid motion (the prescribed displacement and rotation, the center, the joint's rotation) are not parameters: `System.parameters()` does not list them and no gradient with respect to them is returned. That waits for decision B2, with the other prescribed values.

## 7. What masking reserves

Masking keeps every unknown in the system and fixes the matrix pattern. Two constraint types need more than a mask.

| Type | FEBio | Needed by | Route A | Route B |
| --- | --- | --- | --- | --- |
| Linear constraints | `FELinearConstraintManager`, which the solver consults when it numbers equations and prepares a step | No open input checked. The published suture annuloplasty may: its paper names "a linear constraint boundary condition", and FEBio has three features that could be meant, two of them terms and one not linear ([valve_workflow.md](valve_workflow.md), section 4.2) | Eliminate through a sparse transformation u = T q applied to the matrix and residual (`bsr_mm`) | Enforce by penalty or multipliers as a term |
| Rigid bodies and joints | `FERigidSolver`: rigid body unknowns replace the nodes' own | A body that responds to load: the last step of the published clip procedure. The published step of the mitral dilation model does not need them: its bodies are moved by the input, and that is built without unknowns | The same transformation, with rigid body unknowns as extra entries of the field table and their own update rule | Stiff penalty ties, which is not what FEBio does |

Route A keeps FEBio's formulation and costs a matrix product per iteration with a pattern that is fixed once the constraints are known. No choice is proposed here.

## 8. Constraints that are terms: the linear constraint set and the node distance

Built December 2, 2026 (Handoff K, K3-3), to FEBio at `e4df3f8`. These two are route B of section 7 for what FEBio itself enforces that way: they are nonlinear constraints (`FENLConstraint`), which add a force and a stiffness and take part in the augmentation. The boundary condition `linear constraint` is another feature ([valve_workflow.md](valve_workflow.md), section 4.2) and is not this.

### What FEBio does

| Item | Linear constraint set (`FELinearConstraintSet`, `FECore/FEAugLagLinearConstraint.cpp`) | Node distance (`FEDistanceConstraint`, `FEBioMech/FEDistanceConstraint.cpp`) |
| --- | --- | --- |
| Declared as | `<constraint type="linear constraint">` with `linear_constraint` entries of `<node id bc>coefficient</node>` | `<constraint type="node distance">` with `node` (two IDs) |
| Constraint | c_m = sum of coefficient times degree of freedom, one per entry | The distance l of the two nodes against l0: `target`, or with `relative` (the default) the distance at activation plus `target`; not below zero |
| Parameters and defaults | `laugon` AUGLAG (PENALTY 0, AUGLAG 1, LAGMULT 2), `tol` 0.1, `penalty` 1, `rhs` 0, `minaug` 0, `maxaug` 50 | `laugon` 0, `augtol` 0.01, `penalty` 0, `minaug` 0, `maxaug` 10, `target` 0, `relative` 1 |
| Force | -(lambda_m + eps c_m) times the coefficient, at each degree of freedom | Lm (x_a - x_b) / l with Lm = lambda + eps (l - l0): subtracted at node a, added at node b |
| Stiffness | eps a_i a_j between the degrees of freedom of one equation: the derivative | (eps l0 / l^3) r (x) r + (Lm / l) I. The derivative has (eps l0 - lambda) in the first part, so the two agree until the first augmentation |
| Augmentation | Over the set: L0 = norm of lambda, L1 = norm of lambda + eps (c - rhs); converged if abs(L1 - L0) / L1 is within `tol`. If not, lambda += eps (c - rhs) | Converged if abs((Lm - lambda) / Lm) is below `augtol`. If not, lambda = Lm |
| `rhs` | Read by the augmentation and not by the force: in penalty form the set draws c to zero whatever `rhs` is, and with augmentation it converges to `rhs` | |
| Activation | Nothing | The distance of the two nodes at that moment is kept (`Activate`): for a constraint of a step, in the state the step starts from |

The augmentation is the solver's (`FENewtonSolver::DoAugmentations`, called from `FESolidSolver2::Quasin` when the iteration has converged and the model has a nonlinear constraint, an augmented contact interface or an augmented three-field domain):

1. Every active component is asked to augment (`FESolver::Augment`): contact interfaces, nonlinear constraints, domains. All are called, also after one has answered no.
2. The count of augmentations of the time step goes up and the count of reformations returns to zero.
3. If one has not converged: the model is updated and the residual computed anew at the same iterate, since the multipliers have changed; the strategy is told (`PreSolveUpdate`); the stiffness is reformed only with `max_ups` 0 or `reform_augment`. The iteration then goes on, with its count, its reference norms and the total increment of the time step as they are. So the iterations of a time step include those after each augmentation.

### What was built

| Piece | How |
| --- | --- |
| The augmentation loop | Not new here: the Newton loop asks every term that acts in the analysis step and defines `Term.augment(state, naug)` ([run_path.md](run_path.md), "Augmentation: the hook of a term"), and follows the three points above. Each of the two terms defines it: it returns whether the multipliers have converged, and changes them if not. In penalty form it answers that it has converged, as FEBio's does |
| Linear constraint set | `constraints/linear_constraint_set.py`: one term per set. The degrees of freedom of all its equations are one flat list, so the force is two launches (the sums c_m, then the forces) and the stiffness one launch over the pairs of each equation, at fixed blocks of the system's buffer. PENALTY and AUGLAG; degrees of freedom `x`, `y`, `z`, `sx`, `sy`, `sz` |
| Node distance | `constraints/node_distance.py`: one term per constraint, four blocks. Newton gets FEBio's stiffness; `exact=True` the derivative. The penalty may follow a load curve |
| History | The multipliers. A time step attempt starts from those of the last converged time step, as FEBio restores its state after a failed one; they are in the restart record of a State. The node distance also keeps its distance at activation there |
| In a step | A `Constraints` section inside a step is read for these two types: the term acts in that step only, and the node distance takes its distance from the state the step starts from. The other constraint types are still refused there |
| Refused, with the reason | LAGMULT (one more unknown per equation); other degrees of freedom; a setting that is not read |

### What was measured

FEBio 4.13.0 at `e4df3f8`, on CPU and on `cuda:6` (Tesla P100, cuDSS), December 2, 2026, with the value of FEBio 4.13.0 in every area (`**FEBIO_4_13`).

| Input | What it has | Steps and iterations, here and FEBio | Agreement |
| --- | --- | --- | --- |
| Suite `nl01` | Four node distance constraints, penalty on a load curve, absolute target zero, quad4 shells, BFGS | 10 and 40; 10 and 40 | Solution norm to 8e-13 |
| Suite `mi01` | A set of 3 equations with augmented Lagrangian on one hex8, BFGS | 10 and 52; 10 and 52 | Norm to 6e-13 |
| Suite `mi19` | A set of 807 equations of six degrees of freedom between two hex8 parts, augmented Lagrangian, BFGS | 4 and 11; 4 and 11 | Norm to 6e-13 |
| `bk_node_distance` | A relative target with augmented Lagrangian and an absolute one in penalty form, beside a nodal load | 47 and 47, the same in every time step | Displacement of every node and stress to 4e-12 |
| `bk_linear_constraint_set` | Augmented Lagrangian with a nonzero `rhs`, three degrees of freedom in one equation; a penalty set with a nonzero `rhs` | 21 and 21 | To 4e-12. The augmented set ends at 0.0090 and 0.0101 for `rhs` 0.01; the penalty set at 0.0011 for `rhs` 0.02 |
| `bk_constraints_in_step` | Both declared in the second of three steps | 27 and 27 | To 3e-12. The node distance takes the distance the nodes have when its step starts; after the step the block is where the load alone holds it |
| The tangent against central differences of the residual | | | Penalty forms: FEBio's is the derivative, 1e-7. Node distance with a multiplier: the exact tangent is the derivative; FEBio's is not |
| The gradient of a displacement with respect to `penalty`, `target`, the load and the material, penalty forms, adjoint against central differences | | | Within 1e-6 relative |

### Gradients

- **Penalty forms**: differentiable. `penalty` (both) and `target` (node distance) are device arrays and parameters of the system.
- **Augmented forms**: refused by the adjoint (`adjoint_ready` False). The multipliers are what the iteration left, and they are not carried by the State. Carrying them, held as found in the forward run, is the same step as for the anchors of sticky contact (K3-4, [sensitivity.md](sensitivity.md)).
- **A node distance with `relative` that a later step declares** is refused too: its distance at activation is that of an earlier state.

### The boundary condition by elimination: what it needs of the shared table

Built since, on that table (`constraints/linear_constraints.py`; the status of December 2 at the head of this note has what was built and measured). What follows was written before, as the list of what the table had to allow, and is kept as the reading. FEBio's `<bc type="linear constraint">` (`FELinearConstraint`, `FELinearConstraintManager`; suite `mi04`, `mi05`, `mi37`) removes the parent degree of freedom from the equations, which is the mechanism the rigid bodies need too, so it is to use the table of dependent entries of the rigid bodies note of Handoff K (`rigid_bodies.md`, section 5.2: for each dependent entry its master entries with a 3 x 3 matrix for columns and one for rows, and three operations: carry the residual, carry the blocks, spread a vector) and not a second one. Read at `e4df3f8`, this is what the linear constraint asks of it, beyond what a rigid node asks:

| Point | FEBio | What the table needs |
| --- | --- | --- |
| One component | The parent is one degree of freedom, u_p = offset + sum of a_k u_k. It is marked fixed so that it gets no equation (`FELinearConstraint::Activate`); the other components of the node keep theirs | A dependent entry of which one component depends and two stay free: the row of the 3 x 3 matrices for that component, and the mask on that component only |
| A child of another component | `mi05` ties z of one node to x of another, with -1 | Off-diagonal entries in the 3 x 3 matrix of a master |
| Rows and columns | The same coefficients carry the residual (`AssembleResidual`: R_k += a_k R_p) and both sides of the stiffness (`AssembleStiffness`: a_k K a_l) | T = L, with both constant in the displacement: the reduced tangent is the derivative |
| Coefficients on a load curve | `mi37` puts `value` of a child on a load curve; the manager reads the current value wherever it assembles | The matrices of a dependent entry refreshed at every time, as the arm of a rigid node is at every iterate |
| The parent's value | Written after every update, u_p = offset + sum of a_k u_k with the current coefficients (`Update`) | "Spread" applied to the solution with the offset, not only to an increment |
| The first right-hand side | `PrepStep` takes the increment the parent has to make, m_up = offset + sum of a_k u_k - u_p, and `AssembleStiffness` moves K m_up to the right-hand side only if the offset of the constraint is not zero. With an offset of zero and a coefficient that has changed with its load curve (`mi37`) the parent takes its new value at the first update and the right-hand side has nothing of it | The spread of a prescribed increment, as for the nodes of a body the input moves, switched by the offset |
| Children that are prescribed | Their increment times the carried stiffness goes to the right-hand side | Nothing new: the carried blocks are in the buffer `apply_tangent` reads |
| Chains | A parent may not be a child of an active constraint (`FELinearConstraintManager::Activate` fails) | None: one level, refused by the coverage report otherwise |
| Steps | The constraint is a step component: the parent is fixed while it acts and open after | The same rule as a `rigid` condition declared in a step |

Gradients: with a table that is constant in the displacement the three operations are linear maps, so the adjoint needs only their transposes, which the same kernels give with rows and columns exchanged.

**A parent on the shell displacement (read December 4, 2026, Handoff X1).** The pin of a shell's midsurface at the mesh position is one constraint per component between the two faces of a node, u = -w, which can be written with the parent on either face. FEBio assembles the two ways differently, by our reading at `e4df3f8` (the same in develop at `a2a2bda`). `InitTable` keys the table by the global degree of freedom, `m_LCT(node, dof)` (lines 305 to 318); `AssembleResidual` and `AssembleStiffness` look it up as `m_LCT(en[nodei], i % ndn)` (lines 381, 428, 432), with `ndn` the element's degrees of freedom per node, so the element-local position stands for the global index. For a solid the two agree (x, y, z are local 0 to 2 and global 0 to 2). An `elastic-shell` element packs x, y, z, sx, sy, sz per node (`FEElasticShellDomain::UnpackLM`), and sx is global 12 (displacement 0 to 2, rotation 3 to 5, rigid rotation 6 to 8, velocity 9 to 11, shell displacement 12 to 14, `FESolidModule.cpp`, lines 37 to 53): a parent `sx` is looked up among the rotation columns and not found, so its residual and stiffness are dropped instead of carried to the child, while `Update` still writes w = -u. The matrix profile (`BuildMatrixProfile`, line 138) is built from the global index and is not affected.

Measured (FEBio 4.13.0 at `e4df3f8`, the pinned build): on `sh_cf_hencky_mid_sx_parent_tri3_t01_h10` (parent `sx`) FEBio takes 267 iterations and ends about 1 percent of the largest displacement from FEBio-Warp; on the same pin with parent `x` and child `sx` (`sh_cf_hencky_mid_tri3_t01_h10`) FEBio takes FEBio-Warp's iterations and agrees to 1e-12, and the `linear constraint` set of the Constraints section gives the same answer to 1e-10. With parent `sx` on the plates at t = 0.1 and 0.3 FEBio stopped at `max_refs` with its residual at round-off. Here the parent's residual is carried to the children whatever the component ([deviations.md](deviations.md), row 8k): the inputs of this repository write the pin with the parent on the displacement, and the question is number 33 of [open_questions.md](open_questions.md).

## 9. Depends on

Masking of constrained components (run path, section 4). Step activation is in [steps.md](steps.md).

## 10. A suture on a ring: three ways to hold it

December 4, 2026 (Handoff S, S3). A suture annuloplasty draws the end node E of a suture toward its start node S along the annulus, stopping short by a set distance, and holds it there while the valve is loaded (Aslan et al., arXiv:2509.22865, section 2.2.3). The paper names "a linear constraint boundary condition" and gives no FEBio form ([valve_workflow.md](valve_workflow.md), section 4.2). Which form the authors used is decision ANN-4, open: the paper's wording is followed here as the interim rule, and the other two forms are kept beside it.

### What FEBio does, read before building (`e4df3f8`)

| Question | FEBio | Source |
| --- | --- | --- |
| A `linear constraint` declared in a step | A step component like any boundary condition (`FEModelBuilder::AddComponent`: added to the step, deactivated). When the step starts, `FEAnalysis::Activate` activates it, which marks the parent `DOF_FIXED` so that it gets no equation (`FELinearConstraint::Activate`), and then `FELinearConstraintManager::Activate` rebuilds its table from the active constraints only. When the step ends the parent is opened again (`Deactivate`). Nothing is stored at activation: the constraint is in total displacements, u_p = offset + sum a_k u_k, so at the first time step of the step the parent jumps to what its children give it | `FEBioXML/FEModelBuilder.cpp`, `FECore/FEAnalysis.cpp`, `FECore/FELinearConstraint.cpp`, `FECore/FELinearConstraintManager.cpp` |
| How the jump is made | `PrepStep` (from `FESolidSolver2::PrepStep`, every time step) takes m_up = sum a_k u_k + offset - u_p from the state the time step starts from. `AssembleStiffness` moves K m_up to the right-hand side only when the constraint's offset is not zero; `Update`, after every update of the solution, writes u_p = sum a_k u_k + offset. With an offset of zero the first iterate does not see the jump and the first update makes it | The same |
| A nonzero `offset` | Read in total displacement: the parent is held at offset plus the sum. It may follow a load curve (`<offset lc="n">`, `ParseLinearConstraint` attaches a load controller to the parameter), and the current value is what `PrepStep`, `AssembleStiffness` and `Update` read | `FEBioXML/FEBioBoundarySection3.cpp`, `FECore/FELinearConstraint.cpp` |
| Holding E relative to S after a draw | Two ways: one top-level constraint per component, u_E = u_S + offset, with the offset on a curve that rises over the draw and is constant after; or a prescribed draw and a constraint declared in the hold step with the offset the draw left. The first needs a nonzero offset only, and is the form built and tested | |
| The `node distance` target on a load curve | `target` is a double parameter, so volatile, and the file reader attaches a load controller to it when it has `lc` (`FileImport.cpp`); `LoadVector` and `StiffnessMatrix` read it in every evaluation. With `relative` 1, l0 = (distance at activation) + target(t). Here the target's curve was read and ignored until December 4: a silent difference, now followed | `FEBioMech/FEDistanceConstraint.cpp`, `FECore/FEParam.cpp`, `FEBioXML/FileImport.cpp` |

### What was built

| Piece | How |
| --- | --- |
| The offset of a `linear constraint` | `constraints/linear_constraints.py`. The parent's value after every update is the table's spread plus the offset at the time being solved (`Reduction.spread` takes a lift). At the start of a time step, for a constraint whose offset is not zero at that time, m_up is taken from the start state and goes to the first right-hand side with the prescribed increments (`first_lift`, read by the Newton loop and passed to `System.apply_tangent`), as FEBio's `AssembleStiffness` does. A constant offset and one on a load curve |
| The target of a `node distance` on a load curve | `constraints/node_distance.py`: the curve's value at the time being solved multiplies `target`, in the force and the stiffness |
| Not built | A `linear constraint` declared in a step (refused as before). Gradients through either (refused as before) |

### The ring

`sh_two_step_suture_ring_prescribed`, `sh_two_step_suture_ring_linear`, `sh_two_step_suture_ring_distance` of `references/small_problems` (`generate_suture_ring.py`): 36 x 2 quad4 shells of the Lee-Sacks leaflet material, thickness 0.396, between radii 6 and 10 as a shallow cone; the outer edge is the annulus. The inner edge is pinned. The annulus is pinned except an arc of eight nodes around S (0 degrees) and E (30 degrees, three element edges along, a chord of 5.18), which is free. Static, two steps of ten time steps: step 1 draws E toward S until the two are 3 apart; step 2 applies 3 kPa with the suture held. At 6 and 13.3 kPa FEBio 4.13.0 does not complete the prescribed form (it diverges in step 2 with no time stepper to cut the step); the other two complete there. FEBio 4.13.0 at `e4df3f8`, skyline, one thread, under a second each.

| Form | What step 2 holds | FEBio's iterations (step 1, step 2) | Here, CPU; on a P100 (`cuda:1`, cuDSS) FEBio's counts in all three | Displacement and stress, every node and element, 21 states, CPU and P100 |
| --- | --- | --- | --- | --- |
| Prescribed displacement of E, top level, held | E in space | 57, 65 | 58, 65 (6 against 5 in one time step) | 2.2e-12, 1.1e-12 |
| `linear constraint` u_E = u_S + offset(t), per component | The vector from S to E | 55, 62 | 55, 62, the same in every time step | 3.2e-12, 2.0e-12 |
| `node distance`, relative, target(t), augmented Lagrangian | The distance from S to E | 91, 72 | 91, 72, the same in every time step | 3.2e-12, 1.9e-12 |

The three side by side, the same in FEBio's results and here to the digits shown. The force in the suture is the residual at E of the same state on the model without the suture (in mN: kPa times mm²; FEBio logs no reaction at an eliminated parent).

| Form | S to E after step 1 | After step 2 | E moves in step 2 | S moves in step 2 | Annulus polygon, end of step 1 and end, against the start | Force in the suture, end of step 1 and end |
| --- | --- | --- | --- | --- | --- | --- |
| Prescribed | 3.810 | 3.403 | 0 | 1.523 | 2.73 % and 2.84 % longer | 443 and 463 |
| Linear constraint | 3.000 | 3.000 | 1.133 | 1.133 | 2.81 % and 3.31 % longer | 198 and 203 |
| Node distance | 3.000 | 3.000 | 1.133 | 1.133 | 2.81 % and 3.31 % longer | 198 and 203 |

What the ring shows, and what it does not:

- The differences between the forms come from S being free in this case. With S free, the prescribed form does not draw E to 3 from S (S follows E and the two end 3.81 apart), and it pulls E with more than twice the force, against the ring, where the other two pull S and E together.
- With S pinned (the same ring, S added to the pinned nodes; run once on December 4, not stored), u_E = u_S + offset is a prescribed u_E: the `linear constraint` and the prescribed form give the same states to 1e-14, with the same iterations (53 and 45) here and in FEBio 4.13.0. The `node distance` does not: it holds the length only, and E turns about S under the pressure, up to 0.41 from the other two. On a valve whose annulus is pinned except what the repair moves, S is pinned, so the choice is between holding E in place (prescribed, or the linear constraint, which is then the same) and holding a length.
- The `linear constraint` and the `node distance` agree with S free only because the line from S to E barely turns here.
- The polygon of the annulus nodes gets longer. That is not a finding about sutures: a closed polygon through pinned nodes can only shorten by straightening, so a draw between them reappears as stretch of the edges next to the moved nodes, and the measure also runs through the folded nodes of the span. A suture's reduction is better reported as the nominal one (the span drawn in, over the perimeter), the perimeter with S to E taken directly, and the largest stretch of an annulus edge.
- What the ring does not test: a draw of most of the span (it draws 42 percent of a three-edge span; a suture over 6 to 12 annulus nodes stopping 0.4 short draws 85 to 94 percent, which folds the span and may bring it into contact with itself), a dynamic step, a pressure above 3 kPa, and, in these three cases, the back face of E, which is free here and is held with the front face on the valve (as the band does, [valve_workflow.md](valve_workflow.md), section 4.2). The three pinned cases below hold it.
- The paper's sentence on the linear constraint is about keeping the spacing of adjacent annulus nodes, separate from the draw (read from the arXiv text, December 4, 2026). A chain of such constraints is refused by FEBio (a parent may not be a child); the legal form is a star, several parents following one node, which moves an arc as a rigid translation. Which the authors used waits for their file (ANN-1). For the valve (Handoff S, S4) MJ chose, on December 4, the prescribed draw of E with the other two forms as arguments (ANN-4).

**The back face, with S pinned (December 4, 2026).** On the valve, the annuloplasty project holds E's back face with its front face. It first wrote the back face as the parent of a `linear constraint` (sx of E = sx of S + offset in the linear form, sx of E = x of E in the node distance form). FEBio 4.13.0 does not carry a shell dof that is a parent (question 33 of [open_questions.md](open_questions.md); section 8). On this ring with S pinned and one more node T (next to E, past it) tied to E:

- With those layouts, FEBio stopped the linear form at t 0.7 (8 to 10 iterations per time step, then a NaN). Its states up to then agree with FEBio-Warp's to 3.4e-12, since the back faces' children are pinned there.
- FEBio failed the node distance form in its first time step, where FEBio-Warp completed it. These runs are not stored.
- Written with front-face parents, all three agree. These are the cases `sh_two_step_suture_ring_pinned_*`, made by the same generator:

| Case | How the back faces are held | FEBio 4.13.0 iterations (steps 1, 2) | FEBio-Warp |
| --- | --- | --- | --- |
| `pinned_linear` | The front faces of E and T follow S with the offset; their back faces are drawn by the same vector (`prescribed shell displacement`). With S pinned, this is the same constraint on both faces | 50, 52 (the prescribed form's) | FEBio's iterations in every time step, 3.4e-12 |
| `pinned_distance` | E's front face follows its back face (parent `x`, child `sx`) | 108, 59 | FEBio's iterations in every time step, 2.7e-12 |
| `pinned_distance_tied` | Also, T's front face follows E's back face, and T's back face follows E's by a Constraints-section `linear constraint` set (the node distance's penalty, 1e4, and tolerance, 0.01) | 166, 54 | 15 iterations against FEBio's 14 in the first time step, FEBio's after; 3.1e-12. T's back face within 3.4e-4 of E's motion |

The private annuloplasty project writes its suture forms this way. Its linear form is refused when S is free, because E's back face would then need a shell parent.

Tests: `tests/test_suture_ring.py` (quick tier, `constraints`): each form against FEBio's log at every state with FEBio's iteration counts per step within 2, what each holds in step 2, and the coverage report; for the pinned cases also that no shell dof is a parent and that S stays. Run on CPU and on a P100.
