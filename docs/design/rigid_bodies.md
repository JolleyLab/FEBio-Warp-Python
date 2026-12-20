# Rigid bodies as unknowns, connectors, and the rigid wall

A rigid body that responds to load (up to six unknowns), the nodes that follow it, its mass and
inertia, the loads and conditions of FEBio's `Rigid` section, the `rigid lock` and `rigid revolute
joint`, rigid shell parts, and the `rigid_wall` constraint, all in FEBio's formulation. A body the
input fixes or moves in all six components stays geometry, without unknowns
([deviations.md](deviations.md), row 23a; [constraints.md](constraints.md), section 6). It leans on
[steps.md](steps.md) (masks per step) and [run_path.md](run_path.md) (the augmentation loop). The
form and its rules are in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **A body has two entries of the field table**, `rigid displacement` and `rigid rotation`, after
  those of the nodes; each component is free, fixed or prescribed per step. The blocks stay 3x3.
- **A node of a body is a dependent entry.** The terms assemble on nodes as always; the system
  then carries the residual and the blocks to the body (`assembly/reduction.py`), which is FEBio's
  `RigidStiffnessSolid` and `FEResidualVector::Assemble` done after assembly. The pattern is fixed.
- **The orientation is a quaternion** updated by FEBio's Cayley composition of the rotation
  increments (`constraints/rigid_system.py`); the entry holds FEBio's rotation vector.
- **Built** as the README's table lists: static and dynamic steps, the rigid loads, initial
  velocities, `rigid` node sets, shell parts, the lock and revolute joint, the wall in penalty form.
  **Refused:** section 6.
- **Gradients:** the wall in penalty form has one; a system with a body that has unknowns is
  refused by the adjoint (section 8).

## 2. How a body enters a solve

```mermaid
flowchart TD
    input["Input<br/>rigid body materials, Rigid section,<br/>bc rigid, connectors"] --> table["Field table<br/>per body: rigid displacement, rigid rotation"]
    input --> dep["Dependent entries<br/>node of a body -> its body, arm z"]
    table --> terms["Terms assemble on node entries"]
    dep --> reduce["Reduction (system)<br/>F += f, M += z x f; blocks to the body"]
    terms --> reduce
    body["Rigid system term<br/>inertia, rigid loads"] --> solve
    conn["Connector terms<br/>lock, revolute joint"] --> solve
    reduce --> solve["Mask and linear solve"]
    solve --> update["Update: translation adds;<br/>rotation by Cayley composition"]
    update --> nodes["Nodes set from the body<br/>u = r + Q (X - r0) - X"]
    nodes --> terms
```

## 3. FEBio's suite inputs

Of the suite at `986005f`, `ri01`, `ri03`, `ri07`, `co42`, `dy05`, `ms04`, `ri09`, `sh01` and the
walls `co08`, `co10`, `tu03`, `dy03` take FEBio's steps and iterations (section 11). The other `ri`,
`rj` and rigid `sh` inputs need what section 6 lists; `co27` merges materials.
`references/febio_suite/scoreboard_cpu.json` names what each lacks.

## 4. What FEBio does

FEBio's source at `e4df3f8` (`FEBioMech/FERigid*.cpp`, `RigidBC.cpp`, `FEResidualVector.cpp`, the
rigid parts of `FESolidSolver2.cpp`, `FECore/quatd.cpp`); our reading, not a statement of the FEBio
team. The arm is z = x - r, from the center of mass r to a node.

### 4.1 Bodies, nodes and equations

- **Bodies and nodes.** One body per `rigid body` material, materials sharing an element merged
  (`FERigidSystem::CreateObjects`); its nodes are those of its parts and of `rigid` node sets
  (section 18), a shell node's back face too with `clamp_shells`.
- **Mass, center, inertia** over the reference parts; a given `center_of_mass` is used as it is,
  also for the inertia (parallel axis rule, `FERigidSolidDomain::CalculateMOI`).
- **Equations** (`FERigidSolver::InitEquations`): after the nodes, one per open component, a coded
  number for a prescribed one, none for a fixed one; a node of a body takes its body's numbers.
- **Residual.** A nodal force f adds f and z x f to the body; the arm is interpolated with alpha_f
  for an element residual (`FEResidualVector::Assemble`). The negated sums are the reaction
  `m_Fr`, `m_Mr`.
- **Stiffness.** With Z the skew matrix of an arm, a block K_ij becomes [K, -K Z_j], [K; Z_i K], or
  the four blocks K, -K Z_j, Z_i K, -Z_i K Z_j (`RigidStiffnessSolid`). It leaves out the change of
  the arm with the rotation, so it is not the derivative of the residual.

### 4.2 The update of a body

- **Increments** (`FERigidSolverNew::UpdateIncrements`): translations add; with q(v) the rotation of
  angle 2 atan(|v| / 2) about v (Cayley), the rotation total Ui becomes the Cayley vector of
  q(ui) q(Ui), on the components with an equation only.
- **Position and orientation** (`UpdateRigidBodies`): r = r_p + Ui + ui; Q = q(ui) q(Ui) Q_p. The
  rotation vector `m_Ut[3..5]` is read back from Q, angle in [0, 2 pi].
- **All rotations known (`m_bpofr`).** In a step where all three rotation components are prescribed
  or fixed, Q is the rotation of the vector of prescribed values, zero for a fixed one, whatever the
  rotation was. Prescribed and open rotations mixed is an error ("Rigid body rotations cannot mix
  prescribed and free components"); `relative` on some rotations only is an error.
- **Nodes:** x = r + Q (X - r0) (`FERigidSystem::UpdateMesh`), at every update and trial.

### 4.3 Dynamics

- **Translation:** Newmark on the center; inertial force -m (alpha_m a + (1 - alpha_m) a_p); mass
  m alpha_m / (beta dt^2).
- **Rotation:** from the Cayley vector of Q Q_p^-1, Newmark forms for w and alpha; h = J w with
  J = R J0 R^T; dh = w x h + J alpha; inertial moment -(alpha_m dh + (1 - alpha_m) dh_p)
  (`InertialForces`); a 3x3 mass block, not symmetric (`RigidMassMatrix`). The formulas are in the
  docstring of `rigid_system.py`.
- **Initial accelerations** include the bodies (`FESolidSolver2::InitAccelerations`); nodes of a
  body take Newmark velocities from their positions. Rigid parts have no element mass.

### 4.4 Conditions and loads

- `rigid_fixed`, `rigid_displacement`, `rigid_rotation`: per component, activation order as
  replayed in `rigid_parts.rigid_motions` ([constraints.md](constraints.md), section 6).
- `rigid_force`: `LOAD` (value, plus with `relative` the reaction at activation); `FOLLOW` (along
  the axis turned with the body, no stiffness); `TARGET` (a line over the step from the reaction at
  activation to the value) (`FERigidForce.cpp`).
- `rigid_moment`: `LOAD` and `TARGET`; `FOLLOW` stops FEBio ("Follower moments are not supported.").

### 4.5 Connectors

A connector (`FERigidConnector`) puts a force and a moment on two bodies and a 12 x 12 matrix,
not symmetric, on their equations. `laugon` is `PENALTY`, `AUGLAG` (default) or `LAGMULT` (nine
multiplier equations). Augmentations update the multipliers between `minaug` and `maxaug` until
`tolerance`, `gaptol` and `angtol` hold; `auto_penalty` acts only there. A connector subtracts its
forces from the reaction of each body. The lock and the revolute joint are in sections 14 and 15.

### 4.6 The rigid wall

`FERigidWallInterface`, a surface constraint on one surface; no body. For the plane a . x = d a
node is projected with a as given, moved by `offset` along n = a / |a|, and gap = -n . (x - q).
Force: area times max(L + eps gap, 0) along n; stiffness area eps n n^T. The area comes from nodal
integration of the reference facets (`FESurfaceConstraint`), not a Gauss rule; they differ on
curved quad4 (`dy03`). `offset` and `penalty` may follow load curves.

## 5. Design as built

### 5.1 The field table

Two variables, one entry each per body with unknowns, numbered after the nodes
(`discretization/fields.py`, `RigidBodyEntries`). A body has unknowns if a component is open in
some step or a connector joins it; otherwise it stays geometry (R3). The nodes keep their
`displacement` entry, marked DEPENDENT in the steps where they follow the body.

### 5.2 The elimination: dependent entries

`assembly/reduction.py` holds a table: for each dependent entry its masters and two 3x3 matrices,
T for columns and A for rows. For a node of a body T = [I, -Z] and A = [I; Z]; for a linear
constraint, constant coefficients ([constraints.md](constraints.md)). Three kernels, run by
`System` after the terms assemble:

| Operation | What | FEBio |
| --- | --- | --- |
| Carry the residual | R_m += A_im R_i | `FEResidualVector::Assemble`; `FELinearConstraintManager::AssembleResidual` |
| Carry the blocks | A K T into slots of an extra slice of the block buffer, laid out once | `RigidStiffnessSolid`; `FELinearConstraintManager::AssembleStiffness` |
| Spread a vector | x_i = T_im x_m | The loop over `ui` in `RigidStiffnessSolid` |

A matrix kept apart by a contact term is carried by a product (`Reduction.transform`). R1 has the
choice. Rules: a master is not dependent; an entry that follows its masters in some steps only has
`own` = 1 and zero matrices elsewhere (`set_own`, `own_in_some_step`).

### 5.3 The matrix pattern

Fixed for the run: a diagonal block per body entry, the blocks between a body's two entries, the
carried blocks, and 16 blocks per connector. The reduced matrix is not symmetric with a connector
or rotational inertia; the solvers take a general matrix.

### 5.4 The body state and the update

The rigid system term holds per body r, Q, v, a, w, alpha, h, dh and the reaction; it commits them
with the time step, rolls Q back on a retry, and carries them in the restart record
(`restart_data`). Body kinematics run on the host, nodes and arms in kernels.
`incremental_update` places bodies and nodes at every trial; `write_total_increment` puts the
composed rotation into Newton's total increment, which the norm counts.

### 5.5 The terms

`RigidSystem`: inertia, the rotational mass block, the rigid loads, the update, the reaction. A
rigid part (`constraints/rigid.py`) adds nothing; mass properties are integrated once on the host
(`rigid_parts.mass_properties`). `RigidLockTerm`, `RigidRevoluteJointTerm`: after the rigid system,
with `augment` (R4). `RigidWall` (`constraints/rigid_wall.py`): gap, force, n n^T blocks per node.

### 5.6 Conditions by step

The replay of activation (`rigid_parts.rigid_motions`) gives each component its state per step; a
component open in a step is an unknown. `bk_rigid_lid_released` (opened in one step of four) and
`bk_rigid_lid_reopened` (opened when a step condition ends) hold this in
`tests/test_rigid_unknowns.py`.

## 6. Not built

Refused with the reason in the coverage report: parent bodies (R7); `LAGMULT` (R5); merged
materials; prismatic, cylindrical, spherical and the older joints, rigid springs, dampers, cables,
`rigid_axial_force`, `rigid_rotation_vector`, `rigid_euler_angles`, follower moments; a revolute
joint's `moment`, damping or `torsion_stiffness`; alpha_f below 1 with a body that has unknowns
(`analysis/steps.py`, `rigid_body_rows`); initial velocities on a geometry body or in a step;
`rigid` on shell nodes and clamped directors; contact other than `sticky` and the contact potential
on a body with unknowns; the wall's augmented form, a wall in a step, wall facets other than tri3
and quad4. The wall force at a prescribed component is not in the nodal reaction.

## 7. The conventions of the body state, as FEBio has them

From `FERigidBody.h`, for whoever converts or exports the state.

| FEBio member | Convention |
| --- | --- |
| `m_r0`; `m_rt`, `m_rp` | Reference center (or the given `center_of_mass`); its current and last converged position |
| `m_qt`, `m_qp` | Unit quaternion (x, y, z, w); x = r + Q (X - r0); increments apply on the left |
| `m_Ut[0..5]` | r - r0, and the rotation vector of Q or the prescribed values |
| `m_vt`, `m_at`, `m_wt`, `m_alt`, `m_ht`, `m_dht` | Of the center; angular ones spatial |
| `m_moi` | About the reference point, reference orientation; current R J0 R^T |
| `m_Fr`, `m_Mr` | Minus what nodes and connectors assemble on the body; zeroed at every residual |
| `m_euler` | `quatd::GetEuler`, Q = Rz Ry Rx, radians, wrapped; `rigid_euler_angles` takes degrees |

## 8. Gradients

| Piece | Gradient |
| --- | --- |
| A body kept as geometry | Its nodes are prescribed entries; the adjoint holds them at zero (`test_rigid_refusals.py`, `GradientTests`) |
| Rigid wall, penalty | Yes: piecewise linear along a constant normal, exact tangent; `penalty` is a parameter (`test_rigid_wall.py`) |
| The three operations | Kernels with inputs and outputs (`test_reduction.py`, `TapeTests`); the adjoint does not spread its solution to dependent entries, so `sensitivity/adjoint.py` and `forward.py` refuse a system with a reduction |
| A body with unknowns, its connectors | None: `adjoint_ready` False (R6); needs the term FEBio's tangent leaves out (R9). With two free rotations beside a fixed one the result depends on the iterates (R8) |

## 9. FEBio `develop`

At `e71ed382` the only change since the pin is `df85bbae`: the Euler angles are unwrapped and treat
gimbal lock (`FERigidBody::SetRotation`), and the Euler outputs read them. No formula changed.

## 10. Decision points

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| R1 | The elimination on the device | Kernels at the system after assembly; a product for a matrix whose pattern changes | FEBio's matrix, a fixed pattern, terms unchanged | MJ, Warp team |
| R2 | How body unknowns enter | Two entries per body after the nodes | Blocks and solvers stay | MJ, Steve |
| R3 | Bodies with no open component | Geometry; `TwoPathTests` checks both paths agree | No cost | MJ |
| R4 | The augmentation loop | The hook `Term.augment(state, naug)` on Newton's loop ([run_path.md](run_path.md)) | One loop for every augmented term | MJ |
| R5 | `LAGMULT` | Refused | Unknowns of a third kind; no input needs it | MJ |
| R6 | A gradient through a body with unknowns | **Proposed:** later; the reduction does not stand in the way | | MJ, Warp team |
| R7 | Parent bodies, the older solver | Refused | No suite input named uses them | Steve |
| R8 | Two free rotations beside a fixed one | **Proposed:** follow FEBio | Raised only if a case shows an effect | Steve |
| R9 | The tangent of a body | **Proposed:** FEBio's for Newton. The derivative is not built; it would come under `exact=True` with R6 (today `exact` only skips the triangle mirroring) | FEBio's iterations | Steve |
| R10 | A lock declared in a later step | Referenced to time zero, as FEBio | Align with FEBio | MJ |
| R11 | The revolute joint with `prescribed_rotation` | FEBio's term between two bodies with unknowns ([deviations.md](deviations.md), row 8d) | Placing the body at the angle left FEBio's iterations | MJ |
| R12 | The triangle a symmetric matrix keeps | MKL Pardiso's lower; references from FEBio built with MKL Pardiso | FEBio's release solver | MJ |
| R13 | A clip surface from SlicerHeart as rigid tri3 parts, which FEBio reads with no tetrahedral fill | **Open.** The clip generator is unchanged until MJ decides | Thickness and density then set mass and inertia by section 16's rule | MJ |

## 11. Tests

Against FEBio references from the same input; quantities and tolerances are in the tests:
`test_reduction.py` (against the dense product), `test_rigid_unknowns.py`, `test_rigid_dynamics.py`,
`test_rigid_moved.py`, `test_rigid_refusals.py`, `test_rigid_contact.py`, `test_rigid_lock.py`,
`test_rigid_revolute.py`, `test_rigid_shells.py`, `test_clip_adjacent.py`,
`test_rigid_nodes_in_step.py`, `test_rigid_wall.py`, `test_augmentation_hook.py`.

## 12. Depends on

The notes named in the opening paragraph, and [restart.md](restart.md) for the restart record.

## 13. What FEBio does that is easy to miss

The first three are followed, since FEBio's iterations depend on them.

- **A symmetric matrix keeps one triangle.** With `symmetric_stiffness` symmetric (the default)
  FEBio stores the lower triangle with MKL Pardiso (`CompactSymmMatrix::Assemble`) and the upper
  with the skyline solver (`SkylineMatrix::Assemble`). The rotational mass block and connector
  matrices are not symmetric, so the solve sees the lower mirrored, in equation order (R12).
- **The stiffness of a time step is formed before its first residual** (`FENewtonSolver::QNInit`),
  with h and dh of the last state.
- **The initial angular acceleration is scaled by beta dt^2**: the mass matrix of the initial
  accelerations sets 1 / (beta dt^2) to 1 for translations, not for the rotation block.
- **The solution vector starts each step from the nodes** (`FESolidSolver2::Init` zeroes `m_Ut`), so
  a body's equation holds its displacement since the step began, and FEBio's norm counts that.

The fourth is not: the state counts the total, and `test_ms04` counts from the start of step 2 to
meet the suite's norm; displacements are unaffected ([deviations.md](deviations.md), row 8r).

Other readings, one line each:

- Nodal loads use the current arm, not the interpolated one (`FERigidSolver::AssembleResidual`).
- A clamped shell node's back face has the arm b = z - d, d the director; `RigidStiffnessShell`
  carries the shell blocks with it.
- `rigid_axial_force` has a stiffness that assumes its points are the centers of mass.
- `FERigidFollowerForce` (`follower force`, `follower moment`) are other entries; not read.
- The wall's stiffness is the derivative only for a unit plane vector; otherwise it lacks a factor
  |a|^2. Half the shell thickness offsets the wall only for the old shell domain.
- The lock with `auto_penalty` under BFGS fails in FEBio 4.13.0 on the small case (negative
  Jacobian after the first augmentation raises the penalties).
- With the mini clip's arms turned by `rigid_rotation` in place of the joints, FEBio fails in step 4
  at every density and thread count tried; the cause is not known.
- `TARGET` loads in a static step after a dynamic one stop FEBio on a negative Jacobian (they start
  from a reaction that holds inertia), and this code with it.

## 14. The `rigid lock`

`FEBioMech/FERigidLock.cpp`, `FERigidConnector.cpp`, `FECore/FEStepComponent.cpp` at `e4df3f8`;
built in `constraints/rigid_lock.py`, read by `rigid_parts.rigid_locks`.

| Item | FEBio, followed |
| --- | --- |
| Reference | q_a0 = q0 - r_a(0), q_b0 = q0 - r_b(0), q0 the `joint_origin`; one basis from `first_axis`, `second_axis` |
| Gap, angle | z = Q q_0; c = r_b + z_b - r_a - z_a; ksi = (sum_i e_a,i x e_b,i) / 2 |
| Force | F = L + eps c, M = U + ups ksi; on A: F and z_a x F + M; on B: -F and -(z_b x F) - M |
| Stiffness | `StiffnessMatrix` as written, scaled by -alpha_f: columns use arms and frames at time t, an approximate angle block; not the derivative, not symmetric |
| `AUGLAG` | L += eps c, U += ups ksi unless the relative changes are below `tolerance` and \|c\|, \|ksi\| below `gaptol`, `angtol` (a zero tolerance is not checked) |
| `auto_penalty` | Where \|c\| > `gaptol`, eps *= max(\|c\| / `gaptol`, 100), likewise ups; kept for the rest of the run, also after a step is cut |

What the reading found:

1. **Referenced to time zero.** A component declared in a step is inactive when read
   (`FEBioXML/FEModelBuilder.cpp`), `Init()` runs once for every constraint (`FECore/FEModel.cpp`),
   and activation only sets a flag (`FEStepComponent::Activate`). Both frames are e0 turned by each
   body's rotation, so ksi is zero exactly when Q_a = Q_b, and c does not depend on q0: only the
   time-zero relative pose can be held (R10).
2. **`auto_penalty` meets a stale matrix under BFGS**: FEBio reforms after an augmentation only with
   full Newton or `reform_augment`.
3. **A `TARGET` load of the same step does not see the lock.** It reads `m_Fr` in `Activate()`,
   from the last residual of the step before, where a lock of the new step was not active.
4. **A body a lock joins has unknowns** even if the input holds all six components: FEBio numbers a
   prescribed component and moves the lock's columns on it, whole, to the right-hand side
   (`FELinearSystem.cpp`).
5. **On a retry the raised penalties stay**, as in FEBio (parameters are not in its dump). The
   multipliers stay too, where FEBio's dump restores them: open, [restart.md](restart.md) D2.

No suite input has a lock alone; the cases are `rl_lock_*` (`generate_clip.py`).

## 15. The `rigid revolute joint`, and a contact potential on a body

**FEBio's joint** (`FEBioMech/FERigidRevoluteJoint.cpp`, the same at `e4df3f8` and develop
`a2a2bdac`) is the lock with another angle and rotation blocks. Basis: `rotation_axis` e0
(default z), `transverse_axis` (default x), e2 = unit(e0 x e1), e1 = e2 x e0.

| | ksi | Wba, Wab |
| --- | --- | --- |
| No `prescribed_rotation` | ea_0 x eb_0 / 2 | skew(eb_0) skew(ea_0) / 2, skew(ea_0) skew(eb_0) / 2 |
| With it | With q = Q_b Q_a^-1, a the rotation by theta(t) about ea_0, r = a q^-1: axis of r times its angle | A and R, the matrices of a and r (FEBio's A (I tr Qa - Qa) / 2 at alpha_f 1) |

`rotation` is the angle of `body_b` relative to `body_a`. Built as `RigidRevoluteJointTerm`
(`constraints/rigid_revolute.py`), a `RigidLockTerm` with its own `_gap` and `_rotation_blocks`;
both bodies have unknowns (R11; [deviations.md](deviations.md), row 8d).

**The contact potential puts no force on a rigid body.** `FEContactPotential::LoadVector`
assembles with `FEGlobalVector::Assemble(lm, fe)`, which skips negative equation numbers, and a
node of a rigid body has one (`FERigidSolver::InitEquations` writes -LM - 2). `StiffnessMatrix`
carries the stiffness to the body. `FEEdgeToSurfaceContactPotential::LoadVector` is the same.
Followed: `add_force_off_rigid_nodes` (`contact/in_run.py`), held by `cp_strip_joined_block` in
`test_rigid_revolute.py`. It looks like an oversight in FEBio: `sticky` carries its force.

**The mini clip** (`mc_clip_a` to `mc_clip_d`) runs the clip procedure's four stages against FEBio
develop; stage d sets the clip density to 0.01 because FEBio's fourth step at the published 1e-7
differs between thread counts (the test docstring has it).

## 16. Rigid bodies of shell elements

**FEBio** (develop `a2a2bda`: `FERigidShellDomain.cpp`, `FERigidBody.cpp`, `FEElementTraits.cpp`). A
shell part of a rigid material is a `rigid-shell` domain with the displacement variable only. Mass,
center and inertia are integrated over the reference midsurface with the element's rule
(FE_SHELL_TRI3G6, FE_SHELL_QUAD4G8), `detJ0` = |dX/dr x dX/ds| times the thickness, two levels
through the thickness and no factor 1/2: **the mass of a part is twice its area times its thickness
times its density.** The inertia has no thickness term. A part without thickness has no mass.

**Built** in `rigid_parts._shell_quadrature`, factor 2 included; a rigid shell node has no shell
displacement. A facet's normal and the side of `gap_offset` follow its node order, as in FEBio.
Refused: a moving rigid shell part sharing a node with a deformable shell (a clamped director); one
that turns with no thickness and no `center_of_mass`.

## 17. Static and dynamic steps, `FOLLOW`, initial velocities

- **Static and dynamic steps in one run.** FEBio updates a body by Newmark in every step
  (`FERigidSolverNew::UpdateRigidBodies`), with the static step's own beta and gamma; there the
  rate of angular momentum is (h - h_p) / (gamma dt) + dh_p (1 - 1 / gamma), as `InertialForces` is
  not called. A dynamic step after a static one starts from the body's velocities, with no initial
  accelerations ([steps.md](steps.md), ST4) (`RigidSystem.update`, `enter_dynamic`).
- **`rigid_force` of load_type `FOLLOW`** (`FERigidBodyForce::LoadVector`): the force along its axis
  turned by the current rotation, on the translations, no stiffness.
- **Initial velocities** (`FERigidBodyVelocity`, `FERigidBodyAngularVelocity`): v, w and h = J0 w,
  set when the model activates. In a dynamic step FEBio's `ExternalForces` includes the bodies'
  inertial forces, so the initial accelerations see the gyroscopic moment -w x h, and that dh enters
  the first mass block (`RigidMassMatrix` at time zero).

## 18. A `rigid` node set declared in a step

**FEBio** (`FEBioMech/FERigidNodeSet.cpp`, develop `a2a2bdac`). `Activate`, when the step starts,
gives each node the body and keeps `m_ra = r0 + R^T (x - r)` from where the node and the body are
then; `FERigidSystem::UpdateMesh` places it at `r + R (m_ra - r0)`, so a node taken later keeps its
offset. `InitEquations`, called per step, gives it no equation. `Deactivate` sets `m_rid` to -1 and
nothing else: the node goes on from its displacement, and in a dynamic step its Newmark velocity
carries across.

**Built** (`rigid_parts.step_ties`). For a geometry body the nodes are prescribed in that step
(`FieldTable.tie` takes `m_ra`). For a body with unknowns they are dependent entries throughout,
DEPENDENT only in that step, placed from `R^T (x - r)` at its start (`RigidSystem.tie_nodes`), with
`own` = 1 elsewhere (`Reduction.set_own`).

**Refused** (`step_tie_problem`): nodes of a rigid body already; tied to two bodies or twice in a
step; held by a prescribed condition then; shell nodes; contact on nodes a step ties to a body with
unknowns. **Gradients:** a later-step tie to a geometry body depends on the state the step starts
from, refused (`FieldTable.tied_in_a_later_step`).
