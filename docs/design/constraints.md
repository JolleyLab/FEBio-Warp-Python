# Constraints: prescribed conditions, linear constraints, the node distance

The conditions that prescribe a displacement (`normal displacement`, `prescribed deformation`, a
value per node from a map, `relative`); a rigid body the input moves, kept as geometry; FEBio's
`linear constraint` boundary condition, by elimination; and the `linear constraint` set and the
`node distance` of the `Constraints` section, as terms with FEBio's augmentation. Rigid bodies with
unknowns, the connectors and the rigid wall are in [rigid_bodies.md](rigid_bodies.md); the
`slide-line` in [shape_enforcement.md](shape_enforcement.md); the `rigid cylinder` and the
`nodal tether` in [beams.md](beams.md), section 13.6; the prestrain constraints in
[prestrain_constraints.md](prestrain_constraints.md). It leans on [steps.md](steps.md) (a mask per
step) and [run_path.md](run_path.md) (the augmentation hook). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **A constrained component has a state per analysis step** in the field table: free, fixed,
  prescribed or dependent. The matrix pattern never changes; the mask takes rows and columns out
  (B3).
- **`normal displacement`, `prescribed deformation` and a value per node from a map are prescribed
  displacements** with FEBio's values, and `relative` adds the displacement at activation
  (sections 3, 4). The `scale` of a `normal displacement` has a gradient (B2).
- **A rigid body the input fixes or moves in all six components is geometry** (section 6;
  [deviations.md](deviations.md), row 23a); one with an open component has unknowns
  ([rigid_bodies.md](rigid_bodies.md), section 5).
- **The `linear constraint` boundary condition eliminates its parent** on the table of dependent
  entries the rigid bodies use; **the `linear constraint` set and the `node distance` are terms**
  with FEBio's augmentation (sections 7, 8).
- **Refused**, with the reason in the coverage report: what sections 4, 8 and 10 list.
  `fixed normal displacement` (section 3) is refused as a constraint type the reading does not know
  (no reason given; `constraint_support` returns None, `compiled.py`).

## 2. How a constrained component is handled

```mermaid
flowchart LR
    rec["Boundary records<br/>fixed, prescribed, normal displacement,<br/>prescribed deformation, rigid geometry"] --> table["Field table<br/>per step and component:<br/>free, fixed, prescribed, dependent"]
    rec --> target["Targets at the step time<br/>value x load curve (+ offset if relative)"]
    lc["linear constraint (bc)"] --> red["Reduction<br/>parent carried to children"]
    terms["Terms<br/>linear constraint set, node distance"] --> asm["Assembly"]
    table --> mask["Mask<br/>pattern unchanged"]
    red --> mask
    asm --> red
    target --> rhs["First right-hand side<br/>K times the prescribed increment"]
    mask --> solve["Linear solve"]
    rhs --> solve
    solve --> aug["Converged: augment the terms"]
```

## 3. What FEBio does: conditions on the field table

Our reading of the source at `e4df3f8`, not a statement of the FEBio team.

**`normal displacement`** (`FEBioMech/FEPrescribedNormalDisplacement.cpp`, `FECore/FEPrescribedBC.cpp`):

| Item | FEBio |
| --- | --- |
| Parameters | `scale` (may follow a load curve), `surface_hint`, `relative` |
| Normals | With `surface_hint` 0, at activation: at each corner of each facet, the cross product of the edge to the next corner with the edge to the corner before, in the reference configuration, is added to the node; the sums are normalized, so a node weights its facets by the area those edges span. Another `surface_hint`: the unit vector from the node to the origin |
| Value | The normal times `scale`, on all three displacement components; not the `shell displacement` |
| `relative` | The displacement at activation is added (`FEPrescribedSurface::Activate`, `m_rval`) |

The public inputs with `normal displacement` are model repository project 136, file 3599
(`RVOT1_TPV25.feb`: two, on tri3 tubes, `scale` 22), and project 152 (four per file).

**`prescribed deformation`** (`FEBioMech/FEBCPrescribedDeformation.cpp`): on a node set,
u = scale (F X - X) (`GetNodalValues`), F read row by row, the identity and `scale` 1 unless given.

**A value per node** (`FECore/FEPrescribedDOF.cpp`, `FECore/FEScalarValuator.cpp`): scale(i) times
the load curve, from a constant, a `NodeData` map or a math expression in which a name that is not a
parameter is a map. Row i of the map is read for node i of the condition, unchecked.

**`relative` on a node set** (`FEPrescribedNodeSet::Activate`, `m_rval`): the value at activation
is added to the target. A condition of the model is activated at time zero.

**`fixed normal displacement`** (`FEBioMech/FEFixedNormalDisplacement.cpp`): at activation, one
`FEAugLagLinearConstraint` n . u = 0 per surface node that is not rigid, with the normals of
`FESurface::UpdateNodeNormals`, on `x`, `y`, `z` (on `sx`, `sy`, `sz` with `shell_bottom`), held as
a linear constraint set (section 8). Used by suite `mi38`, `mi40` to `mi42`. Not built, and refused
by the coverage report.

## 4. Design as built: prescribed conditions

- **Normals** (`constraints/normal_displacement.py`, `nodal_normals`): FEBio's corner sums for tri3
  and quad4 facets, once, when the field table is built. A zero sum leaves a zero normal, as
  `vec3d::unit` does.
- **Values** (`discretization/fields.py`, `Prescribed`): each condition becomes three prescribed
  displacements with a scale per entry and the condition's load curve: the normal, with FEBio's
  `scale` as a factor; F X - X times `scale`; or a map's values (`constraints/prescribed.py`), whose
  node set must list the condition's nodes in the same order, since a mismatch would move the wrong
  nodes.
- **`relative`**: `FieldTable.activate`, called by `run` when a step starts, stores the
  displacement of a condition the step declares; one of the model has a zero offset. Built for
  `prescribed displacement`, `prescribed shell displacement` and `normal displacement`.
- **Activation**: "prescribed" when a condition is activated, "open" when its step ends
  (`model/activity.py`). The first right-hand side of a time step takes K times the prescribed
  increment, as FEBio's.

**Refused**, with the reason in the coverage report: `surface_hint` other than 0; tri6 and tri7
facets; a `scale` that is not a number; `relative` and an `F` on a load curve for `prescribed
deformation`; `relative` on `prescribed rotation` (a beam node's rotation across steps is not
compared, `compiled.py`); a math expression that is not a map's name.

**Gradients.** The `scale` of a `normal displacement` is a device array listed by
`System.parameters()` as `"<condition name>.scale"`. It moves the prescribed components u_p, and
dJ/du_p = (direct part) + lambda . dR/du_p comes from the reverse pass of the residual;
`FieldTable.prescribed_parameter_gradients` contracts it with the derivative of the targets, in the
adjoint of one state and in the sweep over a run (`sensitivity/over_steps.py`). The forward
sensitivities, which difference the residual at fixed displacement, leave it out. Other prescribed
values are constants (B2). A `relative` condition declared in a later step makes the states of that
step read the state it starts from: the sweep passes that back (`over_steps.run_gradient`;
[sensitivity.md](sensitivity.md), section 14), and the adjoint of one state refuses such a run.

## 5. Decision points

| ID | Decision | Choice | Decides |
| --- | --- | --- | --- |
| B1 | Linear constraints and rigid bodies with a fixed matrix pattern | Route A of section 7, built: dependent entries carried after assembly ([rigid_bodies.md](rigid_bodies.md) R1). What FEBio enforces as a term stays a term (route B) | Steve |
| B2 | Prescribed values as parameters | (b) device arrays with a gradient, for the `scale` of `normal displacement`; other prescribed values are constants (a) until an input needs them | Warp team |
| B3 | Boundary conditions that change between steps | (a) a mask per step, the pattern kept ([steps.md](steps.md)). Built; open to Steve whether numbering by (node, variable) loses anything | Steve |
| B4 | The rotation of a moved rigid body across steps | FEBio's rules as they are (section 6). No composed rotation of a step with the orientation at its start: FEBio cannot express it, and the published clip turns its arms by joints | Steve, MJ |

## 6. Rigid bodies moved by the input

A body whose six components are fixed or prescribed in every step has no unknowns
(`constraints/rigid_parts.py`, `constraints/rigid.py`; [valve_workflow.md](valve_workflow.md)
W1). Its nodes are prescribed to u = d(t) + Q(t) (X - c) - (X - c), c the `center_of_mass` if
given, else the centroid of a tet4 or hex8 part (`FERigidBody::UpdateCOM`), Q that of the rotation
vector (`FERigidSolverNew::UpdateRigidBodies`); fixed in all six, they are fixed. The term adds no
force, stiffness or mass.

Which condition holds a component in which step is FEBio's order of activation (`RigidBC.cpp`),
replayed in `rigid_parts.rigid_motions`. Each combination was run in FEBio 4.13.0, for a
translation and a rotation:

| Conditions on the component | FEBio, and here unless said |
| --- | --- |
| Prescribed by the model with `relative` | Translation: reference taken once, at the start. Rotation: an error unless all three are `relative`; refused with FEBio's reason |
| Prescribed in step 1, then fixed, or fixed by the model and prescribed in step 1, then fixed | Kept |
| Prescribed in step 1, `relative` in step 2 | Translation continues. Rotation: an error unless all three are `relative`, refused; then the increments add to the rotation vector |
| Prescribed in step 1, without `relative` in step 2 | The second curve, from zero |
| Left open in step 2 after a step condition ends, also over a fixed condition of the model (`FERigidFixedBCNew::Deactivate`) | Open: here the body then has unknowns ([rigid_bodies.md](rigid_bodies.md), section 5.6) |
| Prescribed by the model, fixed by step 1 | The fixed condition does nothing |
| A step prescribes one rotation and fixes another | The fixed one is zero in that step; the coverage report names it |
| Fixed or prescribed nodal condition on nodes of the body | Fixed: no effect, reported. Prescribed: an error ("Rigid nodes cannot be prescribed"), refused |

**Nodes tied to a body** (`FERigidNodeSet`, the `rigid` boundary condition) are prescribed with the
body's nodes (`rigid_parts.tied_nodes`); shell nodes are refused (FEBio clamps them,
`clamp_shells`). In a step: [rigid_bodies.md](rigid_bodies.md), section 18.

**The first increment** of a moved body's nodes is linear in the rotation increment, as FEBio's
(`FERigidSolver::RigidStiffnessSolid`), while the nodes move by the rotation
(`FieldTable.rigid_first_increments`). Sticky contact depends on it
([contact.md](contact.md#sticky-contact-penalty-form)).

**Gradients.** The nodes are prescribed entries, which the adjoint holds; the motion is not a
parameter (B2). A revolute joint gives its bodies unknowns, which the adjoint refuses
([rigid_bodies.md](rigid_bodies.md), section 8).

A contact potential with a surface on a moved body is not compared with FEBio.

**Tests.** `tests/test_rigid_moved.py` and `tests/test_rigid_refusals.py` (section 9).

## 7. Elimination or a term

A fixed pattern holds every unknown in the system. Two kinds of constraint need more than a mask.

| Route | What | Used for |
| --- | --- | --- |
| A | Eliminate: a dependent entry follows its masters, u_i = T_im u_m; its residual and blocks are carried to them after assembly. A matrix product per iteration on a pattern fixed once | FEBio's `linear constraint` boundary condition and the nodes of a rigid body, which FEBio eliminates (`FELinearConstraintManager`, `FERigidSolver`) |
| B | A force and a stiffness, every unknown kept, with augmentation | FEBio's nonlinear constraints (`FENLConstraint`): the `linear constraint` set, the `node distance`, the rigid wall, the connectors |

Each follows FEBio's own form (B1). Lagrange multipliers as unknowns (`LAGMULT`) are refused where
FEBio offers them.

## 8. Constraints that are terms, and the linear constraint by elimination

### 8.1 What FEBio does: the two terms

| Item | Linear constraint set (`FELinearConstraintSet`, `FECore/FEAugLagLinearConstraint.cpp`) | Node distance (`FEDistanceConstraint`, `FEBioMech/FEDistanceConstraint.cpp`) |
| --- | --- | --- |
| Declared as | `<constraint type="linear constraint">` with `linear_constraint` entries of `<node id bc>coefficient</node>` | `<constraint type="node distance">` with `node` (two IDs) |
| Constraint | c_m = sum of coefficient times degree of freedom | The distance l of the nodes against l0: `target`, or with `relative` (default) the distance at activation plus `target`; not below zero |
| Defaults | `laugon` AUGLAG (PENALTY 0, AUGLAG 1, LAGMULT 2), `tol` 0.1, `penalty` 1, `rhs` 0, `minaug` 0, `maxaug` 50 | `laugon` 0, `augtol` 0.01, `penalty` 0, `minaug` 0, `maxaug` 10, `target` 0, `relative` 1 |
| Force | -(lambda_m + eps c_m) times the coefficient | Lm (x_a - x_b) / l, Lm = lambda + eps (l - l0): minus at a, plus at b |
| Stiffness | eps a_i a_j within one equation: the derivative | (eps l0 / l^3) r (x) r + (Lm / l) I. The derivative has (eps l0 - lambda) in the first part: the two agree until the first augmentation |
| Augmentation | L0 = norm of lambda, L1 = norm of lambda + eps (c - rhs); converged if abs(L1 - L0) / L1 is within `tol`, else lambda += eps (c - rhs) | Converged if abs((Lm - lambda) / Lm) is below `augtol`, else lambda = Lm |
| `rhs` | In the augmentation only: the penalty form draws c to zero, the augmented form converges to `rhs`. It may follow a load curve; one on any other setting is refused | |
| Activation | Nothing | The distance at that moment is kept: for a constraint of a step, in the state the step starts from |
| On a load curve | | `penalty`; `target`, read in every evaluation (`FEParam`, `FileImport.cpp` attaches the controller) |

The augmentation is the solver's (`FENewtonSolver::DoAugmentations`, from `FESolidSolver2::Quasin`
when the iteration has converged): every active component is asked (`FESolver::Augment`), also
after one has answered no; the count of augmentations rises and that of reformations returns to
zero; if one has not converged, the residual is computed anew at the same iterate, the strategy is
told (`PreSolveUpdate`), and the stiffness is reformed only with `max_ups` 0 or `reform_augment`.
The iteration goes on with its count, reference norms and total increment.

### 8.2 The terms as built

- **The loop** is the Newton loop's hook ([run_path.md](run_path.md), "Augmentation: the hook of a
  term"), as above. A term's `augment` says whether its multipliers converged; in penalty form, yes.
- **Linear constraint set** (`constraints/linear_constraint_set.py`): one term per set; the degrees
  of freedom of all its equations are one flat list, so the force is two launches and the stiffness
  one, at fixed blocks. Degrees of freedom `x`, `y`, `z`, `sx`, `sy`, `sz`. The displacement read is
  that of the end of the time step, also with alpha_f below 1, as FEBio's `m_rt - m_r0`.
- **Node distance** (`constraints/node_distance.py`): one term per constraint, four blocks. Newton
  gets FEBio's stiffness; `linearize(exact=True)` the derivative.
- **History**: the multipliers, and the distance at activation. An attempt starts from those of the
  last converged time step; they are in a State's restart record ([restart.md](restart.md)).
- **In a step**: a `Constraints` section in a step is read for these two, for edge-to-surface
  sliding contact and for the slide line (`STEP_CONSTRAINTS`, `analysis/steps.py`); the term acts in that step only.
- **Refused**: LAGMULT (an unknown per equation); other degrees of freedom; a setting not read.

### 8.3 The `linear constraint` boundary condition

FEBio's `<bc type="linear constraint">` (`FECore/FELinearConstraint.cpp`,
`FECore/FELinearConstraintManager.cpp`), u_p = offset + sum a_k u_k, and how it is built
(`constraints/linear_constraints.py` on `assembly/reduction.py`):

| Point | FEBio | Here |
| --- | --- | --- |
| The parent | Marked fixed, so no equation (`Activate`); the other components of its node keep theirs | A dependent entry whose constrained components are `DEPENDENT` and whose others stay unknowns (`own`) |
| Residual and stiffness | R_k += a_k R_p; a_k K a_l on both sides (`AssembleResidual`, `AssembleStiffness`) | One link per (parent entry, child entry): the coefficients at (parent component, child component) of a 3 x 3 matrix, off the diagonal for `mi05` (z follows x); the residual carried by the transpose |
| The parent's value | Written after every update (`Update`) | The table's `spread` with the offsets as a lift, from the Newton hook |
| A coefficient or `offset` on a load curve | Read at the current time wherever the manager assembles (`ParseLinearConstraint` attaches the controller) | The matrices and offsets rewritten at the time being solved |
| The first right-hand side | `PrepStep` takes m_up = offset + sum a_k u_k - u_p; `AssembleStiffness` moves K m_up there only for a nonzero offset. With offset zero a parent whose coefficient changed takes its new value at the first update | The same (`first_lift`) |
| Chains | A parent may not be a child (`FELinearConstraintManager::Activate` fails) | Refused |
| The reaction | Nothing stays on the parent; a child reports its share (`FESolidSolver2::Residual`, `m_Fr`) | The same (`carry_reaction`) |
| In a step | A step component (section 10) | Refused |

Also refused: a child at a node that is a parent in another component, which FEBio accepts and the
table, which rules by entry, does not; a parent another condition names; degrees of freedom other
than the displacement and the shell displacement; a model that also has a rigid body with unknowns
(one table per system, the two not merged).

### 8.4 A parent on the shell displacement

FEBio assembles the two ways of writing u = -w (parent on either face) differently, by our reading
at `e4df3f8`, the same in develop at `a2a2bda`. `InitTable` keys the table by the global degree of
freedom, `m_LCT(node, dof)` (lines 305 to 318); `AssembleResidual` and `AssembleStiffness` look it
up as `m_LCT(en[nodei], i % ndn)` (lines 381, 428, 432), the element-local position. For a solid
the two agree. An `elastic-shell` element packs x, y, z, sx, sy, sz (`FEElasticShellDomain::UnpackLM`)
while sx is global 12 (`FESolidModule.cpp`, lines 37 to 53): a parent `sx` is not found, its
residual and stiffness are dropped, and `Update` still writes it. The profile
(`BuildMatrixProfile`, line 138) uses the global index and is not affected.

Here the parent's residual is carried for any component ([deviations.md](deviations.md), row 8k;
[open_questions.md](open_questions.md), question 33). On `sh_cf_hencky_mid_sx_parent_tri3_t01_h10`
FEBio does not reach the answer it gives with parent and child swapped; `tests/test_shell_closed_forms.py`
holds this code to the swapped form. The inputs of this repository put the parent on the
displacement.

### 8.5 Gradients

- **Penalty forms**: differentiable; `penalty` (both) and `target` (node distance) are device
  arrays and parameters.
- **Augmented forms**: refused by the adjoint (`adjoint_ready` False): the multipliers are what the
  iterations left and are not carried per State ([sensitivity.md](sensitivity.md), section 14). So
  is a `relative` node distance declared in a later step.
- **The elimination**: the table is constant in the displacement, so the reduced tangent is the
  derivative, but the adjoint does not spread its solution to dependent entries and refuses a
  system with a table (`sensitivity/adjoint.py`).

## 9. Tests, and what this leans on

| File | What it holds |
| --- | --- |
| `test_normal_displacement.py` | Normals, values, `relative`, refusals; `bk_normal_displacement_tube` against FEBio 4.13.0; the gradient in `scale`, static and dynamic |
| `test_prescribed_deformation.py` | The `mp_*` inputs through the run path against FEBio's stress; `bk_ring_in_tube` up to its opening, which is not run (the contact potential's own matrix is not read by `apply_tangent`) |
| `test_prescribed_nodal_map.py` | A value per node; `sh_annulus_map` against FEBio |
| `test_relative_hold.py`, `test_relative_gradient.py` | `relative` against FEBio on `sh_relative_hold_ring_*`; its gradient against differences of whole runs |
| `test_constraint_terms.py` | Suite `nl01`, `mi01`, `mi19`, and `bk_node_distance`, `bk_linear_constraint_set`, `bk_constraints_in_step`, on FEBio's iterations; tangents, augmentation, gradients |
| `test_linear_constraints_bc.py` | Suite `mi04`, `mi05`, `mi37` on FEBio's steps, iterations and norm |
| `test_reduction.py` | The table's three operations against dense products and on a tape; its rules |
| `test_patch_constraints.py` | Patches sewn by elimination and by sets ([patch_planning.md](patch_planning.md), section 6) |
| `test_rigid_moved.py`, `test_rigid_refusals.py` | Section 6: the `bk_rigid_lid_*` cases and `bk_rigid_tied_nodes` against FEBio; refusals; a tet4 centroid; the gradient in the block's material |
| `test_suture_ring.py` | Section 10 |

Step activation is in [steps.md](steps.md).

## 10. A suture on a ring: three ways to hold it

A suture annuloplasty draws the end node E of a suture toward its start node S and holds it while
the valve is loaded (Aslan et al., arXiv:2509.22865, section 2.2.3). The paper names "a linear
constraint boundary condition" and gives no FEBio form ([valve_workflow.md](valve_workflow.md),
section 4.2), so three forms are built and compared.

**What FEBio does** (`e4df3f8`), beyond section 8.3:

- **A `linear constraint` declared in a step** is a step component (`FEModelBuilder::AddComponent`):
  `FEAnalysis::Activate` fixes the parent, `FELinearConstraintManager::Activate` rebuilds the table
  from the active constraints, `Deactivate` opens the parent. Nothing is stored at activation.
- **A nonzero `offset`** is in total displacement and may follow a load curve, read by `PrepStep`,
  `AssembleStiffness` and `Update` (`FEBioXML/FEBioBoundarySection3.cpp`). E held relative to S is
  then one constraint per component of the model, u_E = u_S + offset, the offset rising over the
  draw and constant after: the form built.
- **The `node distance` target** is a volatile double: with `relative` 1,
  l0 = distance at activation + target(t) (`FEDistanceConstraint.cpp`, `FileImport.cpp`).

**The ring** (`references/small_problems/generate_suture_ring.py`): 36 x 2 quad4 Lee-Sacks shells,
thickness 0.396, a shallow cone between radii 6 and 10, the outer edge the annulus, the inner edge
pinned, an arc of eight annulus nodes around S and E free. Static, two steps of ten: E drawn toward
S until 3 apart; then 3 kPa with the suture held. Cases `sh_two_step_suture_ring_*`:

| Case | What step 2 holds |
| --- | --- |
| `prescribed` | E in space: a prescribed draw, held at the top level |
| `linear` | The vector from S to E: u_E = u_S + offset(t) per component |
| `distance` | The distance: `node distance`, relative, target(t), augmented |
| `pinned_linear` | S pinned; the front faces of E and of T (the node past E) follow S with the offset, their back faces drawn by the same vector |
| `pinned_distance` | S pinned; E's front face follows its back face (parent `x`, child `sx`) |
| `pinned_distance_tied` | Also T's front face follows E's back face, T's back face E's by a constraint set |

`tests/test_suture_ring.py` holds each against FEBio 4.13.0's log at all 21 states, the iteration
counts, within 2 per step, and what each form holds; the pinned cases also that no shell degree of freedom is a parent
and that S stays. With S free the forms hold different things; with S pinned the linear form is a
prescribed u_E ([finding](../../findings/2026-12-04_suture-forms-on-a-ring.md)).
