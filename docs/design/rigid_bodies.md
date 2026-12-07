# Rigid bodies as unknowns, joints under load, and the rigid wall

Design note, December 2, 2026 (v0.3). Built since, on `main` and recorded in section 13: the rigid wall, the elimination, and bodies with open components in static and dynamic steps. v0.3: decision R4 as MJ answered it; section 13. v0.2: `main` gained an augmentation loop the same day, which changes decision R4; the wall's area rule is corrected in section 4.6. Nothing here is settled. It is the first deliverable of thread K1 of Handoff K, written before the code so that it can be read and corrected first.

**Scope.** A rigid body that responds to load (up to six unknowns per body), the nodes that follow it, its mass and inertia in a dynamic step, the loads and conditions of FEBio's `Rigid` section, the connectors between two bodies, and the `rigid_wall` constraint, all in FEBio's formulation (decision W1 of [valve_workflow.md](valve_workflow.md), taken by MJ on December 2: FEBio's rigid system). It also fixes the mechanism by which unknowns are eliminated, which the linear constraints of thread K3 share (decision B1 of [constraints.md](constraints.md), route A). A rigid body that the input fixes or moves in all six components stays as it is: geometry, without unknowns (`constraints/rigid_parts.py`).

**Not in scope.** Newton, the physics library: no code, conversion or choice for it is planned here (MJ, December 2). Section 7 writes down FEBio's conventions of the body state, which a later conversion would need.

**What this rests on.** FEBio's source at `e4df3f8`, read in full for this note: `FEBioMech/FERigidSolver.cpp` and `.h`, `FERigidBody.cpp` and `.h`, `FERigidSystem.cpp`, `RigidBC.cpp`, `FERigidRotationVector.cpp`, `FERigidEulerAngles.cpp`, `FERigidMaterial.cpp`, `FERigidSolidDomain.cpp`, `FERigidNodeSet.cpp`, `FERigidForce.cpp`, `FERigidConnector.cpp`, `FERigidLock.cpp`, `FERigidWallInterface.cpp` and `.h`, `FESolidLinearSystem.cpp`, `FEResidualVector.cpp`, the rigid parts of `FESolidSolver2.cpp` (`InitEquations`, `InitAccelerations`, `PrepStep`, `UpdateKinematics`, `UpdateIncrements`), and the quaternion functions of `FECore/quatd.h` and `quatd.cpp` that these call. Not yet read in full, and read before each is built: the joints other than the lock, the rigid springs and dampers, `FERigidShellDomain.cpp`, `FERigidCable.cpp`, the follower loads, and the rigid plot and log classes. The same files were compared with FEBio `develop` at `e71ed382` (section 9). The coverage of the suite at `986005f` on `main` `b3876c0`. Nothing was run for this note.

## 1. Summary

- **A body has two entries of the field table**, `rigid displacement` and `rigid rotation`, each a 3-vector, after the entries of the nodes. Each component is free, fixed or prescribed per analysis step, as every other component is. The matrix keeps its 3x3 blocks.
- **A node of a body keeps its displacement entry and becomes a dependent entry**: it is not solved for, its value is set from the body after every update, and what the terms assemble on it is carried to the body's entries. No term changes: a term still sees nodes with displacements.
- **The elimination is done once, at the level of the system**, on the block buffer and the residual that the terms have filled, by three small kernels (carry the residual, carry the blocks, spread an increment). It is FEBio's `RigidStiffnessSolid` and `FEResidualVector::Assemble` applied after assembly instead of during it. No matrix product is needed for the terms with a fixed pattern.
- **The matrix pattern stays fixed.** The blocks that the elimination adds are known when the system is built, from which term blocks touch a dependent entry in any step.
- **The rotation of a body is a quaternion, kept in the State.** Within a time step FEBio composes the rotation increments through the Cayley transform and applies the total to the rotation at the start of the time step. The entry `rigid rotation` holds FEBio's rotation vector, which is what a prescribed rotation sets and what the solution norm counts.
- **The same mechanism serves linear constraints** (K3): a dependent entry with constant coefficients in place of the arm of a rigid node.
- **Nearly every joint input of the suite uses augmented Lagrangian.** The loop for it is in the Newton solver on `main` since December 2 (added with the prestrain constraints), and thread K3 adds the hook of a term to it, `Term.augment(state, naug)` (MJ's answer to decision R4). The connectors and the wall use that hook; K1 builds no loop.
- **The rigid wall is a plane, and independent of all of this**: a penalty force on the nodes of a surface, with a constant normal.
- **Gradients.** The rigid wall in penalty form is differentiable. A system with a body that has unknowns is not, at first: it says so (`adjoint_ready` False) and the adjoint refuses it. Section 8 says what a gradient through a body would need and where the result depends on the iterates.

## 2. How a body enters a solve

```mermaid
flowchart TD
    input["Input<br/>rigid body materials, Rigid section,<br/>bc rigid, connectors"] --> table["Field table<br/>node entries, and per body:<br/>rigid displacement, rigid rotation<br/>free, fixed or prescribed per step"]
    input --> dep["Dependent entries<br/>node of a body -> its body, arm z"]
    table --> terms["Terms assemble as today<br/>residual and blocks on node entries"]
    dep --> reduce["Reduction (system level)<br/>residual: F += f, M += z x f<br/>blocks: K -> body rows and columns"]
    terms --> reduce
    body["Rigid system term<br/>inertia, rigid loads"] --> solve
    conn["Connector terms<br/>lock, joints, springs"] --> solve
    reduce --> solve["Mask and linear solve<br/>pattern unchanged"]
    solve --> update["Update<br/>translation: add<br/>rotation: Cayley, quaternion in the State"]
    update --> nodes["Dependent entries set from the body<br/>u = r + Q a - X"]
    nodes --> terms
```

## 3. What the suite inputs need

From the coverage report on `main` (`b3876c0`) and the inputs. All are refused today.

| Need | Inputs where nothing else is missing |
| --- | --- |
| A body with free components, `bc rigid`, `rigid_force` | `ri01` |
| The same with `rigid_fixed`, `rigid_displacement`, `rigid_rotation` | `ri03`, `ri07`, `co42`, `ms04`, `sh16`; `dy05` (dynamic) |
| `rigid_moment` | `sh42`, `sh44` |
| A rigid shell part (quad4) | `ri09`, `sh01` (built: section 16; both take FEBio's steps and iterations, norm within 5e-12) |
| `bc rigid` alone reported missing (to be read before they are counted) | `sh08`, `sh09` |
| `rigid_rotation_vector`, `rigid_euler_angles` | `ri10`, `ri11` |
| `rigid_cable` | `ri08` |
| `rigid joint` (the older joint, `FERigidJoint`), augmented Lagrangian | `ri02`, `ri04`, `ri05`, `ri06`, `sh46` |
| Revolute and prismatic joints, augmented Lagrangian | `rj01`, `rj05`; `rj02` (dynamic); `rj04` (with initial velocities); `sh47` |
| Cylindrical joint, augmented Lagrangian | `rj06`, `rj15` |
| Prismatic joint with a `rigid spring` | `rj08`, `rj09` |
| Spherical joint | `rj10` (dynamic) |
| `rigid lock` with revolute and prismatic joints, augmented Lagrangian, tet4 | `rj16` (dynamic) |
| `rigid_wall`, penalty | `co08`, `co10`, `tu03`; `dy03` (dynamic); `co27` (also a body) |

Every `rigid_force` and `rigid_moment` of the suite has `load_type` `LOAD` and `relative` 0, so `FOLLOW` and `TARGET` (which the clip procedure uses) need generated cases with a FEBio reference. The planes of the walls are along a coordinate axis in all but one input (`-1,0,-0.1,-0.6`), and `co08` has its `offset` on a load curve: the wall moves.

## 4. What FEBio does

At `e4df3f8`. "Body" is `FERigidBody`; "arm" is the vector from the center of mass of a body to one of its nodes, z = x - r.

### 4.1 Bodies, nodes and equations

| Item | FEBio |
| --- | --- |
| Which bodies exist | One per `rigid body` material; materials that share an element are merged into one body (`FERigidSystem::CreateObjects`). The body takes the name and the data of its first material |
| Which nodes follow a body | The nodes of its parts (`m_rid`), and the nodes of a node set under the boundary condition `rigid` (`FERigidNodeSet`), from its activation to its deactivation. At activation the node's reference in the body is taken from where it is then: a = r0 + Q^T (x - r). With `clamp_shells` (the default) a shell node also has its back face follow the body |
| Mass, center, inertia | Mass: the integral of the density over the parts. Center of mass: the density-weighted integral of the reference positions, unless `center_of_mass` is given. Inertia about the center, in the reference orientation, by the parallel axis theorem from the inertia about the origin, which is integrated with the product of two shape functions (`FERigidSolidDomain::CalculateMOI`) |
| Equations | After those of the nodes: up to six per body. An open component gets an equation; a prescribed one gets a coded number and a unit diagonal; a fixed one none (`FERigidSolver::InitEquations`). A node of a body gets the coded numbers of its body in place of its own |
| Residual | A nodal force f on a node of a body adds f to the force equations of the body and z x f to its moment equations. The arm is interpolated with alpha_f between the last converged state and the current one when an element residual is assembled (`FEResidualVector::Assemble`), and is the current one when a single component is assembled (`FERigidSolver::AssembleResidual`, used by nodal loads). The same sums, with the opposite sign, are the body's reaction force and torque (`m_Fr`, `m_Mr`) |
| Stiffness | An element matrix block K_ij between nodes i and j is carried to the body rows and columns: with Z the skew matrix of an arm, a column node of a body gives [K, -K Z_j], a row node gives [K; Z_i K], and both give the four blocks K, -K Z_j, Z_i K, -Z_i K Z_j (`RigidStiffnessSolid`). Z_j is the current arm and Z_i the arm interpolated with alpha_f. A prescribed body component moves K times its increment to the right-hand side |
| What the stiffness leaves out | The change of the arm with the rotation (a term f x z on the rotation block of the body). So FEBio's tangent of a body is not the derivative of its residual; the lock does carry such a term for its own force |
| Rigid parts | A rigid solid domain has no stiffness, no internal force, no element mass and no inertial force. It does take a body force |
| Clamped shell nodes | The back face has the arm b = z - d with d the director, and `RigidStiffnessShell` carries the shell displacement blocks with it |

### 4.2 The update of a body

| Item | FEBio |
| --- | --- |
| Solution vector | For a body, the translation increments add. The rotation increments of a time step are composed: with q(v) the rotation of angle 2 atan(\|v\| / 2) about v (Cayley), Ui takes the Cayley vector of q(ui) q(Ui) (`FERigidSolverNew::UpdateIncrements`). Only components with an equation are read and written |
| Position | r = r_p + Ui + ui for an open component, the prescribed value less its value at the last state for a prescribed one, unchanged for a fixed one (`UpdateRigidBodies`) |
| Rotation, open or fixed components | Q = q(ui) q(Ui) Q_p, with Q_p the quaternion at the last converged state. The rotation vector `m_Ut[3..5]` is read back from Q |
| Rotation, all three prescribed or fixed (`m_bpofr`) | Q is the rotation of the vector of the prescribed values, with zero for a fixed component, whatever the rotation was (question 14 of [open_questions.md](open_questions.md)). `relative` on some and not all is an error |
| Rotation, prescribed and open mixed | An error: "Rigid body rotations cannot mix prescribed and free components" |
| Nodes | x = r + Q (a - r0) for every node of a body, and its displacement x - X; the back face of a clamped shell node from the rotated director (`FERigidSystem::UpdateMesh`, `UpdateRigidBodies`) |
| When | In every update of the model, also at each trial of the line search, from the accepted increments Ui and the trial increment ui |
| Hierarchy | A body may have a parent body (`m_prb`), with its motion given relative to the parent. An older solver (`FERigidSolverOld`) is kept beside the new one |

### 4.3 Dynamics

| Item | FEBio |
| --- | --- |
| Translation | Newmark on the center of mass: a = (r - r_p) / (beta dt^2) - v_p / (beta dt) + (1 - 1 / (2 beta)) a_p, v from gamma. Inertial force -m (alpha_m a + (1 - alpha_m) a_p) |
| Rotation | With vq the Cayley vector of Q Q_p^-1: w = (gamma / (beta dt)) vq - w_p + (2 - gamma / beta) (w_p + alpha_p dt / 2), rotated by Q Q_p^-1, and the same form for the angular acceleration. Angular momentum h = J w with J = R J0 R^T; its rate dh = w x h + J alpha. Inertial moment -(alpha_m dh + (1 - alpha_m) dh_p) (`InertialForces`) |
| Mass matrix | m alpha_m / (beta dt^2) on the translations, and a 3x3 matrix on the rotations built from J, w, h, dh and the tangent of the Cayley map (`RigidMassMatrix`). Not symmetric |
| Start of a time step | The kinematics are predicted with the position unchanged (`PrepStep`) |
| Initial accelerations | Solved with the mass matrix, bodies included, when a dynamic step starts at time zero (`InitAccelerations`) |
| Initial conditions | `initial_rigid_velocity` sets v; `initial_rigid_angular_velocity` sets w and h = J0 w |
| Nodes of a body | Their velocity and acceleration follow from their positions by the same Newmark formulas as every node, so the mass of an elastic element attached to a body acts on the body through its nodes |

### 4.4 Conditions and loads

| Item | FEBio |
| --- | --- |
| `rigid_fixed` | Fixes the open ones of the components it names when activated; opens those that are fixed when deactivated |
| `rigid_displacement`, `rigid_rotation` | Prescribes one component: value times load curve, plus with `relative` the value at activation. Opens the component when deactivated. The order of activation and its consequences are those already replayed in `rigid_parts.rigid_motions` ([constraints.md](constraints.md), section 6) |
| `rigid_rotation_vector` | Prescribes all three rotation components from `vx`, `vy`, `vz` |
| `rigid_euler_angles` | The same from `Ex`, `Ey`, `Ez`, in degrees, through `quatd::SetEuler` |
| `rigid_force` | `dof` one of the three translations. `LOAD`: the value, plus with `relative` the reaction force of the body at activation. `FOLLOW`: the value along the axis rotated with the body, and no stiffness. `TARGET`: a line from the reaction force of the body at activation to the value, over the analysis step |
| `rigid_moment` | The same for a rotation component, with `LOAD` and `TARGET`; `FOLLOW` is an error at initialization |
| `rigid_axial_force` | A force along the line between a point of each of two bodies, with a stiffness that assumes the points are the centers of mass |

### 4.5 Connectors

| Item | FEBio |
| --- | --- |
| Form | Each connector is a nonlinear constraint between two bodies (`FERigidConnector`): a force and a moment on each body, and a 12 x 12 stiffness on the equations of the two bodies, assembled directly. The stiffness is not symmetric; FEBio warns if the input asks for a symmetric matrix |
| `rigid lock` | Holds the joint origin of body B on that of body A (gap c = r_b + z_b - r_a - z_a) and the two joint frames aligned (angle vector the half sum of e_a x e_b over the three axes). Force F = L + eps c, moment M = U + ups ksi, with L and U the multipliers. Positions and frames are interpolated with alpha_f |
| `laugon` of the lock | Three values: `PENALTY`, `AUGLAG` (the default) and `LAGMULT`, which adds nine multiplier equations to the system |
| Augmentation | L and U take the trial values until the changes of force and moment are below `tolerance` and the gap and angle below `gaptol` and `angtol`, between `minaug` and `maxaug` augmentations. `auto_penalty` multiplies the penalties inside this check, by at least 100, while the gap or the angle is above its tolerance; so it acts only where augmentations are made, and only with `gaptol` or `angtol` |
| Reaction | A connector subtracts its forces from the reaction force and torque of the two bodies |

### 4.6 The rigid wall

| Item | FEBio |
| --- | --- |
| Class | `FERigidWallInterface`, a surface constraint of the `Constraints` section, on one surface. No rigid body is involved |
| Parameters | `laugon` (`PENALTY` or `AUGLAG`), `tolerance`, `penalty`, `offset` (may follow a load curve), `plane` (a, b, c, d) |
| Gap | Per node of the surface, at every update: the node is projected on the plane a . x = d, the projection is moved by `offset` along the normal n = a / \|a\|, and gap = -n . (x - q). The projection itself uses a as given, so the two agree for a unit normal |
| Force | Per facet and per node of it: (L + eps gap) if positive, times the reference area the facet gives the node, along n. L is the multiplier of the node. The facets are integrated at their nodes (the base class `FESurfaceConstraint` asks for nodal integration), not by a Gauss rule: the two differ on a curved quad4 surface |
| Stiffness | eps times that area times n n^T on the node, where L + eps gap is positive or zero. For a plane with a unit vector this is the derivative; for another vector the derivative has its squared length as a factor |
| Shell thickness | An offset of half the thickness is taken for the nodes of the old shell domain only; for the shells built here it is zero |
| Augmentation | L takes max(L + eps gap, 0) until the relative change of its norm is below `tolerance` |

## 5. Proposed

### 5.1 The field table

| Topic | Proposal | Why |
| --- | --- | --- |
| Body entries | Two variables, `rigid displacement` (FEBio's `Rx`, `Ry`, `Rz`) and `rigid rotation` (`Ru`, `Rv`, `Rw`), one entry each per body with an unknown in some step, numbered after the node entries | FEBio numbers the body equations after the nodal ones. An entry is a 3-vector, so the blocks stay 3x3 and the solvers are untouched |
| Their state per step | Free, fixed or prescribed per component and per analysis step, from the replay of activation that `rigid_parts.rigid_motions` already makes; a component that no condition holds is free | The same three states and the same per-step masks as every other entry ([steps.md](steps.md)) |
| Nodes of a body | Keep their `displacement` entry (and `shell displacement`, where clamped), marked dependent: not free, not prescribed, value set from the body | The pattern does not change and every term, output and contact search keeps reading nodal displacements |
| Which bodies | A body is given unknowns if a component is open in any step, or if a connector acts on it (the revolute joint too, since December 4, 2026: section 15). A body with no open component in any step stays on the path of November 29 (geometry, nodes prescribed) | Every test of bodies as moving geometry stays as it is. Decision R3 |
| Refused, with the reason | A parent body, the older rigid solver, prescribed and open rotations mixed (an error in FEBio), `LAGMULT` of a connector | Decisions R5 and R7 |

### 5.2 The elimination: dependent entries

One table, held by the system, built when the system is built:

- For each dependent entry i: its master entries m and, for each, two 3x3 matrices, T_im for columns and L_im for rows. For a node of a body the masters are the two entries of the body, with T = [I, -Z] and L = [I, -Z_alpha], Z the skew matrix of the current arm and Z_alpha that of the arm interpolated with alpha_f. With alpha_f = 1, which is all the code has until K3-1 lands, the two are the same.
- For a linear constraint (K3), the masters are the child entries and the matrices are the constant coefficients on the components concerned; the other components of the parent stay free. The offset of the constraint is a constant beside the table.

Three operations, each one kernel launch, applied by `System` after the terms have assembled:

| Operation | What it does | FEBio counterpart |
| --- | --- | --- |
| Carry the residual | R_m += L_im^T R_i for every dependent entry; for a body also the reaction force and torque. The dependent entries are then masked | `FEResidualVector::Assemble`, `FERigidSolver::AssembleResidual`; `FELinearConstraintManager::AssembleResidual` |
| Carry the blocks | Every block (i, j) of the buffer with a dependent row or column adds L^T K T to the blocks of the masters: two blocks if one side is dependent, four if both. The targets are slots of an extra slice of the block buffer with fixed (row, column) pairs | `RigidStiffnessSolid`, `RigidStiffnessShell`; `FELinearConstraintManager::AssembleStiffness` |
| Spread a vector | x_i = sum of T_im x_m, used before K is applied to an increment (the prescribed increment of the first right-hand side; a matrix-free product) | The loop over `ui` in `RigidStiffnessSolid` |

This is choice (a) of decision R1. It gives FEBio's reduced matrix entry for entry, costs work only on the blocks that touch a dependent entry, and needs no change in a term. Two other forms were considered:

- **A matrix product L^T K T with `warp.sparse.bsr_mm`**, as [constraints.md](constraints.md), section 7, first outlined. It is the same matrix. It multiplies the whole stiffness at every reformation to change the few rows of the bodies, and it needs the two transformation matrices built as block matrices. It is the natural form for a matrix whose pattern follows the solution, so it is kept for exactly that: the blocks of a contact term that are in a matrix of their own (`contact_matrix`) are carried by a product when a surface lies on a body with unknowns (K1-5). What K1 needs of `contact/` for that is one place where the system may transform that matrix; nothing inside a contact term.
- **Assembly straight into body rows, as FEBio does it.** Every kernel that writes a block would have to know about bodies. Rejected.

### 5.3 The matrix pattern

| Topic | Proposal |
| --- | --- |
| Pattern | Fixed for the run, as today. Added to it: one diagonal block per body entry (always present, as for every entry), the blocks between the two entries of a body, the carried blocks of section 5.2, and 16 blocks per connector between the entries of its two bodies |
| Steps | The dependent entries of a `rigid` condition declared in a step exist from the start; in a step where the condition does not act their carried blocks hold zeros and the nodes are ordinary entries. The same rule as for a term that does not act in a step |
| Density | A body is coupled to every free node that shares an element, a spring or a contact block with one of its nodes, so its six rows and columns are as full as its interface is large. FEBio's matrix has the same rows. What that costs the direct solvers is to be measured on `ri01` and on the clip arms, and reported |
| Symmetry | The reduced matrix is not symmetric with a connector, with rotational inertia, or with alpha_f below 1. The linear solvers here take a general matrix already |

### 5.4 The body state and the update

| Topic | Proposal | Why |
| --- | --- | --- |
| In the State | A small record of device arrays, one row per body: position r, quaternion Q, and in a dynamic step v, a, w, alpha, h, dh; the reaction force and torque. Section 7 has the conventions | FEBio keeps exactly these on the body. A State must be enough to evaluate the residual again, and to continue a run ([restart.md](restart.md)) |
| The entries | `rigid displacement` holds r - r0. `rigid rotation` holds FEBio's rotation vector of Q (`m_Ut[3..5]`), or the prescribed values where all three are known | What FEBio prescribes, logs (`thx`) and counts in its norms. The quaternion is the state; the vector is read from it, with an angle in [0, 2 pi] |
| Update rule | `UPDATE_RULE` gains "cayley" for `rigid rotation`: the increments of a time step are composed as FEBio composes them, on the free components only. The body is then moved to r_p + Ui + s ui and Q = q(s ui) q(Ui) Q_p at every trial, and the dependent entries are written from it | `FERigidSolverNew::UpdateIncrements` and `UpdateRigidBodies`. The solution norm then counts what FEBio's counts, so the iteration counts can agree |
| Where it is called | Through `Term.incremental_update` of one term, the rigid system, as the beam does: called for every trial and for the increment taken. The one addition to `newton.py` beside it is the composition of the accepted increments of the `rigid rotation` entries, in the place where those of beam rotations are composed | The coordination table of the handoff. K3-1 lands in that file first |
| The first right-hand side | K times the increment of the prescribed body components, spread to the nodes linearly in the rotation increment and carried back | As FEBio. It is what `FieldTable.rigid_first_increments` does today for a moved body |
| Rotations all known | Q from the prescribed values alone, zero for a fixed component | Question 14, followed as it is. The coverage report already names such a step |

### 5.5 The terms

| Term | What it adds | Notes |
| --- | --- | --- |
| Rigid system | The inertial force and moment and the mass blocks of every body (dynamic steps); `rigid_force`, `rigid_moment` and the other rigid loads; the update of section 5.4 | One term for all bodies, on the device, a row per body. The rotational mass block is not a number times the identity, so it is written by the term, as the beam writes its rotational inertia |
| A rigid part | Nothing, as today's geometry part: no stiffness and no element mass. Mass, center and inertia of the body are integrated once on the host when the system is built, by FEBio's formulas | `FERigidSolidDomain` |
| Connector | One term per connector type, with its 16 blocks between two bodies, its multipliers as history (committed with the time step), and `augment`, the hook of thread K3 (decision R4) | The lock first; then revolute and prismatic. Each is read in full before it is built |
| Rigid wall | One term on the node entries of its surface: the gap, the force and the n n^T blocks on the diagonal of each node; the nodal area from the reference geometry by FEBio's rule; `offset` on a load curve | Independent of the rest and built first (K1-4). Goes through the `Constraints` section, refused today, which is lifted for this type; K3 lifts it for its own types |

### 5.6 Conditions by step

The replay of activation exists (`rigid_parts.rigid_motions`). What changes is the last column of its table in [constraints.md](constraints.md), section 6: a component that is open in a step is an unknown and the body runs, where today it is refused. Each such row gets a comparison with FEBio when it is built (K1-2), starting with the two the notes say were seen in FEBio and are not stored: a body fixed by the model and prescribed in step 1 that springs back in step 2, and a prescribed component that a step-declared condition opens.

## 6. The order of work

As the handoff has it, with what the reading adds.

| # | Piece | First checked on |
| --- | --- | --- |
| K1-4 | The rigid wall, penalty form | `co08`, `co10`, `tu03`, `dy03` |
| K1-1a | Dependent entries and the three operations, with a test that needs no rigid body: a hand-built table on a small elastic problem against the matrix product L^T K T | Itself. This is what K3's elimination builds on, so it lands on `main` on its own, early |
| K1-1b | Bodies with free components, static: the entries, the update, `rigid_force` and `rigid_moment` with `LOAD` | `ri01`, `ri03`, `ri07`, `sh42`, `sh44`; and `bk_rigid_lid_moved` run on the new path, which must give what the geometry path gives |
| K1-1c | Dynamics: mass, inertia, initial conditions; `FOLLOW` and `TARGET` | `dy05`; a generated block on an elastic one against FEBio |
| K1-2 | Conditions by step | `ms04`; a generated two-step input, released in step 2 |
| K1-3 | The lock, with `augment` on K3's hook; revolute, prismatic and the older `rigid joint` | `rj01`, `rj05`, `ri02`, `ri04` to `ri06`, then the rest |
| K1-5 to K1-7 | Contact against a body with unknowns; the clip's last stage; outputs | As the handoff |

## 7. The conventions of the body state, as FEBio has them

For whoever converts or exports the state later. All from `FERigidBody.h` and the functions that write its members.

| Quantity | FEBio member | Convention |
| --- | --- | --- |
| Reference point | `m_r0` | The center of mass in the reference configuration, in global coordinates: computed from the density and the reference geometry, or the `center_of_mass` of the material where given. A given point is used as it is, also for the inertia, whether or not it is the true center |
| Position | `m_rt`, `m_rp` | The current position of that point, global coordinates; the value at the last converged state |
| Orientation | `m_qt`, `m_qp` | A unit quaternion (x, y, z, w in `quatd`) that takes a reference vector to its current direction: a point of the body is at x = r + Q (X - r0). The identity at the start. Applied on the left: an increment dq gives dq Q |
| Total displacement and rotation | `m_Ut[0..5]` | r - r0, and the rotation vector of Q (axis times angle, angle in [0, 2 pi] as `quatd::GetAngle` returns it), or the prescribed values where all three rotations are known |
| Velocity, acceleration | `m_vt`, `m_at` | Of the center of mass, global frame |
| Angular velocity, acceleration | `m_wt`, `m_alt` | Spatial (global) frame |
| Mass, inertia | `m_mass`, `m_moi` | The inertia about the reference point in the reference orientation, global axes; the current one is R J0 R^T |
| Angular momentum and its rate | `m_ht`, `m_dht` | Spatial frame, about the center of mass |
| Reaction | `m_Fr`, `m_Mr` | Force, and torque about the center of mass, global frame: minus what the nodes of the body and its connectors assemble on its equations. Zeroed at every residual |
| Euler angles | `m_euler` | From `quatd::GetEuler`: X, Y, Z with Q = Rz(Z) Ry(Y) Rx(X), radians, Y in [-pi/2, pi/2], recomputed from Q at every update and so wrapped. The `rigid_euler_angles` condition takes degrees |
| Units | | Those of the input; FEBio has no unit system of its own. Angles in radians, with the one exception above |
| Body index | `m_nID` | In the order of the rigid materials, after merging |

## 8. Gradients

Stated plainly, as the handoff asks.

| Piece | Differentiable | Why, and what it would take |
| --- | --- | --- |
| A body fixed or moved by the input (the path of November 29) | As today: the nodes are prescribed entries and the adjoint treats them so | Unchanged |
| The rigid wall, penalty form | Yes. The force is linear in the displacement along a constant normal while a node is in contact, and its tangent is exact. Built with a gradient check, with `penalty` as a parameter | A node entering or leaving contact is a kink, as in every contact here |
| The rigid wall, augmented Lagrangian | No (`adjoint_ready` False) | The multipliers are history of the augmentations |
| The three operations of section 5.2 | Written as kernels with inputs and outputs, so a tape passes through them | Needed by K3's linear constraints, whose table is constant: with them the reduced tangent is the exact derivative and nothing else is needed |
| A body with unknowns, static | Not at first: the rigid system says `adjoint_ready` False and the adjoint refuses the system. In principle it is differentiable where the state is a function of the converged solution: the converged Q does not depend on the path when all three rotations are free, when one is free, or when all are known | It needs the term FEBio's tangent leaves out (section 4.1), under `exact=True` only, the adjoint solved in the reduced unknowns and spread to the nodes, and a gradient check. Decision R6 |
| A body with two free rotation components and one fixed | No, and not only for lack of code | Rotations about two axes do not commute, and FEBio composes the increments of the two free components as rotations and stores only those two. The orientation reached then depends on the sequence of iterates, as a beam's does. Followed as FEBio does it; the coverage report will say so |
| A body in a dynamic step | No | The reverse sweep over time steps would need the body's kinematics in its chain |
| `TARGET` loads, `relative` loads | No | They read the reaction of the body when their step starts: history across a step boundary |
| Connectors with augmentations | No | Multipliers, and `auto_penalty`, are history of the augmentations |

## 9. Where the reading differs from the handoff, and FEBio `develop`

None of these contradicts the handoff's plan; each changes a detail of it.

- **The `ri` problems need more than free components.** `ri02`, `ri04`, `ri05` and `ri06` need the older `rigid joint` with augmented Lagrangian, `ri08` needs `rigid_cable`, `ri10` and `ri11` the two rotation conditions that the reading refuses today. With bodies alone: `ri01`, `ri03`, `ri07`, and `ri09` once a rigid shell part is read.
- **The joints of the suite are augmented Lagrangian.** Every joint input that sets `laugon` sets it to 1, and the default of the lock is `AUGLAG`. So "penalty form, then augmented Lagrangian" holds as an order of building, but no suite input verifies a joint in penalty form. The loop was added to `main` on December 2 with the prestrain constraints (`solvers/nonlinear/newton.py`, after `FENewtonSolver::DoAugmentations`), and thread K3 adds the hook `Term.augment(state, naug) -> bool` to it (branch `mattjolley/augmentation-loop`): a term returns True when its multipliers have converged, otherwise replaces them and returns False; it keeps the multipliers of the last converged time step itself. The lock also has a third form, `LAGMULT`, with multipliers as equations.
- **`auto_penalty` of the lock acts only in the augmentation check**, and only with `gaptol` or `angtol`. The published clip step names penalties of 100 with `auto_penalty`, so it depends on the loop too.
- **`rigid_moment` has two load types that run.** `FOLLOW` is an error at initialization. `rigid_force` with `FOLLOW` has no stiffness.
- **The arms follow alpha_f.** Rows use the arm interpolated between the last state and the current one; columns use the current arm. With `alpha_f` below 1 (K3-1) the left and right matrices of section 5.2 differ, which the table allows for.
- **The wall can move** (`offset` on a load curve in `co08`), and its normal is normalized where its projection is not.
- **FEBio `develop` (`e71ed382`).** In the files read, the only change since the pin is commit `df85bbae`: `FERigidBody::SetRotation` unwraps the Euler angles against their previous values and treats gimbal lock; `quatd::GetEuler` and `rot2euler` handle gimbal lock; the `Euler angle` plot variable and the `EulerX` to `EulerZ` log variables read the unwrapped angles; two plot variables gain a unit. No formula of the rigid solver, the conditions, the loads, the connectors or the wall changed. The Euler angles are built as the pin has them, and moved with the pin (decision 5 of the handoff).

## 10. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| R1 | How the elimination is done on the device | (a) At the level of the system, on the block buffer and the residual, by kernels over the dependent entries; a matrix product only for a matrix whose pattern changes. (b) A matrix product L^T K T for everything. (c) Every term assembles into body rows | (a). FEBio's matrix, a fixed pattern, no change in a term, and the same table serves K3 | MJ, Warp team |
| R2 | How body unknowns enter the field table | Two entries per body after the node entries, masked per step like every entry. Or a system of their own beside the nodal one | Two entries | MJ, Steve |
| R3 | Bodies with no open component | Keep them on the geometry path of November 29. Or move every body to the new path, where a fully prescribed body is a body whose six components are prescribed | Keep, so that every existing test is unchanged and such a body costs nothing. One test runs a moved body on both paths. The revolute joint placed at its angle ([deviations.md](deviations.md), row 8d) stayed on the geometry path until December 4, 2026, when it became a term (section 15) | MJ |
| R4 | The augmentation loop | Answered by MJ, December 2: K3 builds it, as the hook `Term.augment(state, naug)` on the loop `main` has. K1 builds none | The connector terms and the wall with `AUGLAG` define `augment` and nothing else; what they need of the hook that it lacks is reported to K3 | Decided |
| R5 | `LAGMULT`: multipliers as equations | Build; refuse | Refuse for now. It adds unknowns of a third kind; no input in hand needs it | MJ |
| R6 | A gradient through a body with unknowns | Within K1, after K1-3, for static steps (section 8). Or later, with K3-4 | Later. The reduction is written so that it does not stand in the way | MJ, Warp team |
| R7 | Parent bodies and the older rigid solver | Build; refuse | Refuse. No suite input among those named uses them | Steve |
| R8 | Two free rotations beside a fixed one | Follow FEBio, whose result then depends on its iterates. Or ask whether it is intended | Follow, and say so in the coverage report. Not raised as a question unless a case shows a visible effect | Steve |
| R9 | The tangent of a body | FEBio's, which leaves out the change of the arm and the stiffness of a follower force. Or the derivative | FEBio's for Newton, so that the iterations are FEBio's; the derivative only under `exact=True`, when R6 is taken up | Steve |

## 11. Verification

FEBio's test suite first (`986005f`), on CPU and on a GPU as each test is written; a generated input, with a reference from FEBio 4.13.0 at `e4df3f8`, only where the suite has no case.

| What | Against |
| --- | --- |
| The three operations | The matrix product L^T K T and L^T R on a hand-built table; the reduced tangent against differences of the reduced residual with a constant table |
| Mass, center of mass and inertia of a body | Closed forms for a hex8 block and a tet4 body; FEBio's log of `ri01` if it prints them |
| A body with free components | The suite inputs of section 3 as each need is met: steps, iterations and the solution norm, with `tools/suite_scoreboard.py`; then the displacement of every node against a FEBio log on one of them |
| The new path against the old | `bk_rigid_lid_moved` with the lid given entries by force: the same displacements, to round-off |
| `FOLLOW`, `TARGET`, a release in step 2, the clip's last stage | Generated inputs, FEBio references |
| The rigid wall | `co08`, `co10`, `tu03`, `dy03`; the gap and the nodal area on one facet written out; a gradient check |
| Connectors | The `rj` inputs; the gap and angle of a lock against its tolerances |
| What is refused | A test per reason, as `tests/test_rigid_refusals.py` does |

Every test of `tests/test_rigid_moved.py` and `tests/test_rigid_refusals.py` stays as it is, except the refusals that become runs, which are replaced by a comparison in the same change.

## 12. Depends on

Masking and steps ([run_path.md](run_path.md), [steps.md](steps.md)); the replay of rigid conditions ([constraints.md](constraints.md), section 6); the hook of the beam ([beams.md](beams.md)); `alpha_f` (K3-1) for the interpolated arm; the pattern that grows, for contact against a body ([linear_solve.md](linear_solve.md)).


## 13. What is built and measured

**The rigid wall (K1-4), December 2, 2026**, on `main` (`constraints/rigid_wall.py`, `tests/test_rigid_wall.py`), penalty form. Suite inputs against the suite's stored values, with FEBio's strategy and the stiffness of FEBio 4.13.0 (`FEBIO_4_13`), on CPU and on a Tesla P100 with cuDSS:

| Input | Steps (FEBio) | Iterations (FEBio) | Norm, CPU | Norm, GPU |
| --- | --- | --- | --- | --- |
| `co08` (the wall moves by its `offset`) | 12 (12) | 105 (105) | 3.7e-9 | 3.8e-10 |
| `co10` | 10 (10) | 48 (48) | 3.2e-13 | 3.2e-13 |
| `tu03` | 11 (11) | 88 (88) | 2.2e-12 | 2.2e-12 |
| `dy03` (a ball falling on a wall, dynamic) | 40 (40) | 167 (167) | 1.0e-11 | 1.2e-11 |

With a Gauss rule for the nodal area, `co08`, `co10` and `tu03` gave the same counts (their surfaces are flat and regular) and `dy03` gave 165 iterations and a norm 7 percent away; FEBio run on the same input showed the two part at the first iterate in contact, which is how the rule was found. The gradient with respect to `penalty` agrees with central differences on a small block. Not built: augmented Lagrangian for the wall, a wall declared in a step, facets other than quad4 and tri3. The wall force at a prescribed component is not added to the nodal reaction force, and that is not compared with FEBio.


**Dependent entries (K1-1a), December 2**, on `main` (`assembly/reduction.py`, `tests/test_reduction.py`). Decision R1 (a) as proposed: a table of dependent entries and three kernels in `System` (carry the residual, carry the blocks, spread a vector). On a hand-built table over a small elastic problem, with two masters for one entry, a prescribed master, an entry that keeps two components, and row matrices that are not the transposes of the column matrices, the matrix of the linear solve, the residual and the product agree with the dense product L K T to 1e-12, on CPU and on a Tesla P100. The adjoint and the forward sensitivities refuse a system with a table. `newton.py` is not touched by it.

**Bodies with open components (K1-1b), December 2**, on `main` (`constraints/rigid_system.py`, `tests/test_rigid_unknowns.py`). As sections 5.1 and 5.4 propose, with one difference: the body state is held by the rigid system term and committed with the time step, as the beam domain holds its rotations, and is not yet a record of the State. The kinematics of the bodies are computed on the host, since the bodies are few; the nodes are placed and their arms formed by kernels.

| Input | What it has | Steps (FEBio) | Iterations (FEBio) | Norm |
| --- | --- | --- | --- | --- |
| `ri01` | A body free in all six, tied nodes, `rigid_force` | 10 (10) | 30 (30) | 4e-13 |
| `ri03` | Two translations open, a translation and a rotation prescribed | 10 (10) | 41 (41) | 2e-12 |
| `ri07` | A knee: the patella free about one axis, springs | 8 (8) | 81 (81) | 3e-13 |
| `co42` | The sticky peel input as published, its body free in x and about y | 27 (27) | 241 (241) | 5e-13 |
| `dy05` | A rigid element under a body force, dynamic | 10 (10) | 10 (10) | 9e-16 |

The same on CPU and on a Tesla P100. Generated cases against FEBio 4.13.0 (`e4df3f8`), displacement of every logged node at every state:

| Case | What it has | Agreement | Iterations |
| --- | --- | --- | --- |
| `bk_rigid_lid_released` | A translation open in one step of four, prescribed before and after | 2.7e-12 | FEBio's 52 |
| `bk_rigid_lid_reopened` | A rotation FEBio opens when a condition of a step ends | 2.2e-12 | FEBio's 30 |
| `bk_rigid_tied_free` | Tied nodes and a free rotation | 4.3e-12 | FEBio's 26 |
| `rb_spin` | A skewed body spun up by moments, dynamic, symmetric stiffness | 2.5e-12 | FEBio's, in every time step |
| `rb_spin_from_zero` | The same from time zero, non-symmetric stiffness, BFGS | 8.1e-13 | FEBio's, in every time step |

A moved body (`bk_rigid_lid_moved`, `bk_rigid_lid_top_level`) gives the same displacements on the geometry path and on the new one, to round-off (decision R3 as proposed).

**What the building found, beyond section 4.**

- **A symmetric stiffness keeps one triangle.** Where the input asks for `symmetric_stiffness` symmetric, which is the default, FEBio stores one triangle of its matrix: the lower with MKL Pardiso (`CompactSymmMatrix::Assemble`), the upper with the skyline solver. The rotational mass block of a body is not symmetric, so the solve sees that triangle mirrored. Without this the spinning body converged in fewer iterations than FEBio's; with it the iterations are FEBio's in every time step. Found first with the skyline build; since December 6, 2026 the code follows Pardiso's lower triangle and the references are made with Pardiso (section 17). It matters for the connectors too, whose stiffness is not symmetric (FEBio warns there).
- **The stiffness of a time step is formed before its first residual** (`FENewtonSolver::QNInit`), when the angular momentum of the body and its rate are still those of the last state.
- **The initial angular acceleration is scaled by beta dt^2.** In the mass matrix of the initial accelerations FEBio sets 1 / (beta dt^2) to 1 for the translation of a body and not for its rotation block. Followed; the reference `rb_spin_from_zero` holds it.
- **The composed rotation increment is written into the Newton loop's total increment**, which the convergence norm counts: one small addition to `newton.py`, a call of a term's `write_total_increment` where the beam's hook is called. No effect was measured on the cases above.
- **Contact on a body with unknowns was refused at first.** The contact terms keep their stiffness in a matrix of their own, which the elimination did not carry (piece K1-5). It does since December 2: see "Since then" below.

Not built yet: clamped shell nodes and rigid shell parts (`sh42`, `sh44`, `sh16`, `ri09`, `sh01`; rigid shell parts built since: section 16), connectors other than the `rigid lock` (built since: section 14), outputs (built since: the rigid body and connector data of FEBio's plot file and log, [output.md, section 3.7](output.md#37-the-outputs-of-the-clip-rigid-bodies-connectors-contact-traction), December 6, 2026). Static and dynamic steps in one run, initial velocities and the load type `FOLLOW` are built since December 6 (section 17), and a `rigid` condition declared in a step (`ms04`) the same day (section 18).

**Since then, on `main` (December 2 and 3).** The system carries the contact stiffness to a body with unknowns (`assembly/reduction.py`), and a sticky grasp by an arm that is free to turn is compared with FEBio (`st_grasp_free_arm`, `tests/test_rigid_contact.py`). Loads of type `TARGET` and loads with `relative` are read, in static and in dynamic steps (`bk_rigid_lid_target`, `bk_rigid_lid_target_dynamic`, `tests/test_rigid_unknowns.py`). Rigid materials that FEBio merges into one body are refused with the reason (`tests/test_rigid_refusals.py`). The status paragraphs of [constraints.md](constraints.md) have each of these as it was built.

## 14. The `rigid lock` as a term (Handoff T, piece T2): built

Read from FEBio's source at the pin (`FEBioMech/FERigidLock.cpp`, `FERigidConnector.cpp`, `FECore/FEStepComponent.cpp`, at `e4df3f8`), December 4, 2026, and built the same day: `constraints/rigid_lock.py` (the term, one per lock), read by `constraints/rigid_parts.py` (`rigid_locks`), compared in `tests/test_rigid_lock.py`. Section 4.5 holds for the other connectors; this section says what the lock computes, and where FEBio's lock differs from a plain reading of it.

**Suite inputs.** Of `rj01` to `rj17`, only `rj16` has a `rigid lock` (one, `LockJoint01`, beside six revolute joints and a prismatic joint; dynamic, 50 steps; 30,439 nodes, 7 bodies). No input of the FEBio test suite has a lock alone (all 549 inputs searched). The comparison is therefore on generated cases, made once by FEBio 4.13.0 (the pinned build, skyline solver) and stored: `rl_lock_*` of `references/small_problems` (`generate_clip.py`; see **What was built**).

**What the term computes (penalty and augmented Lagrangian forms; `laugon` `PENALTY` or `AUGLAG`, the default).**

| Item | FEBio |
| --- | --- |
| Reference | At initialization: q_a0 = q0 - r_a(0), q_b0 = q0 - r_b(0), with q0 the `joint_origin` and r(0) the center of mass at time 0; the frame e0 from `first_axis` and `second_axis` (normalized, the third their cross product, the second made orthogonal), the same for both bodies |
| Kinematics | z = Q q_0 for each body; r, z and the frame e_i = Q e0_i taken at time t and at the last converged state, and interpolated: x = alpha_f x_t + (1 - alpha_f) x_p |
| Gap and angle | c = r_b + z_b - r_a - z_a; ksi = (e_a0 x e_b0 + e_a1 x e_b1 + e_a2 x e_b2) / 2 |
| Force and moment | F = L + eps c, M = U + ups ksi |
| Load vector | On body A: F and z_a x F + M; on body B: -F and -(z_b x F) - M; added to the residual R = F_ext - F_int, as FEBio's `LoadVector` adds them |
| Stiffness | A 12 x 12 matrix on the equations of the two bodies, written out in `StiffnessMatrix` and scaled by -alpha_f. It is not the derivative of the load vector: the rotation columns use the arms and frames at time t (z_t, e_t), not the interpolated ones, and the angle part is the approximation Wba = (sum_i skew(e_b,i) skew(e_a,i^t)) / 2. It is not symmetric. FEBio's matrix is followed as written, so that the iterations are FEBio's (the lesson of the rigid system, section 13: where the input asks for a symmetric stiffness FEBio keeps one triangle, the lower with Pardiso) |
| Augmentation (`AUGLAG`) | At each augmentation: L <- L + eps c and U <- U + ups ksi unless converged; converged when the relative changes of |L| and |U| are below `tolerance` (if not zero), |c| below `gaptol` (if not zero) and |ksi| below `angtol` (if not zero); at least `minaug`, at most `maxaug` augmentations. `PENALTY` makes no augmentation |
| Reaction | The forces of the lock are subtracted from the reaction force and moment of each body (`m_Fr`, `m_Mr`) |
| `LAGMULT` | Nine multiplier equations with another angle constraint (e_b0 - e_a0, e_b1 - e_a1). Not planned |

**Where FEBio's lock differs from the reading of the handoff, and why it matters for the clip.**

1. **The lock is referenced to time zero, whatever step declares it, and only the time-zero relative pose can be held.** A component declared in a step is deactivated when the input is read (`FEBioXML/FEModelBuilder.cpp`), `Init()` runs once for every constraint whether active or not (`FECore/FEModel.cpp`), and a step's activation only sets the flag (`FECore/FEAnalysis.cpp`, `FEStepComponent::Activate`); `m_r0` is the center of mass at initialization (`FERigidBody::SetCOM`). Both frames are the same e0 turned by each body's total rotation, so ksi is zero exactly when Q_a = Q_b, whatever e0; and c = r_b - r_a - Q (r_b0 - r_a0), which does not depend on q0. No `joint_origin` or axes give another pose: q0 only says where the force acts. For the clip, time zero is the closed clip as meshed, so the lock of step 4 is a spring (penalty 100) pulling each arm toward the as-meshed closed pose against the leaflet, which is plausibly what the authors intend; with `gaptol` or `angtol` set it drives the arms to exactly closed. (Confirmed by an independent review of FEBio's source, December 4.)
2. **`auto_penalty` raises the penalty for good.** At each augmentation in which |c| exceeds `gaptol` (or |ksi| exceeds `angtol`), eps (or ups) is multiplied by max(|c| / gaptol, 100); the raised value stays for the rest of the run and is not reset by a later step (`Reset()` does not touch it). With `gaptol` and `angtol` zero, or with `PENALTY`, it does nothing. L is updated with the old eps before the raise. It also fires on the augmentation that `maxaug` forces converged, so the raised value first acts in the next time step. After an augmentation that is not converged FEBio recomputes the residual but reforms the stiffness only with full Newton or `reform_augment` (`FENewtonSolver.cpp`): under BFGS the raised penalty meets a stale matrix, which is followed for FEBio's iterations. Under BFGS this fails in FEBio 4.13.0 on the small case: the first augmentation raises the penalties by about 1e5 and the next iterate has a negative jacobian (penalties 1 and 10 alike). The BFGS case therefore runs without `auto_penalty`, at penalty 100. `AUGLAG` with every tolerance zero and `minaug` 0 never updates L or U, and is then `PENALTY`. The published clip uses penalties 100 with `auto_penalty`; its tolerances are not in the open copy.
3. **The tangent is FEBio's, not the derivative** (table above). For FEBio's iterations it is followed; for the adjoint the exact tangent of the term would be needed (gradients through the clip are out of scope).
4. **The reaction holds the lock's forces, but not those a TARGET load of the same step reads.** A TARGET load takes its starting value from `m_Fr`/`m_Mr` in `Activate()` (`FERigidForce.cpp`), during the step's activation, before any residual of the step; the reaction is zeroed at each residual and each time step, so the value read is that of the last residual of the step before, where a lock declared in the new step was not active. A lock declared at the top level would be in it. Confirmed on the cases: the TARGET moment of the arm starts in step 2 from its reaction at the end of step 1, without the lock, and FEBio's iterations and states follow (the rigid system's `begin_time_step` takes the reference from the committed reaction, and the lock subtracts its forces from the reaction of the trial, as FEBio's `m_Fr -= fa`).
5. **Which triangle FEBio keeps: Pardiso's lower one since December 6, 2026 (first settled on the skyline's upper one, below).** The references are made with the skyline solver, whose `SkylineMatrix::Assemble` keeps ke[i][j] where the global column is at or above the row (J >= I): the upper triangle, as section 13 found for the rotational mass block. (`CompactSymmMatrix::Assemble`, used with Pardiso, reads I >= J; not compared, since no reference of the lock was made with that build.) The term mirrors the upper triangle of its 12 x 12 matrix among the components with an equation, in the order of the equations (the bodies in the order of the materials, translation before rotation), and keeps whole the columns of a prescribed component. Since the triangle is taken in the order of the equations and not of body_a and body_b, swapping the two leaves the matrix as it was: FEBio's runs of `rl_lock_free_pair` and `rl_lock_free_pair_swapped` have the same iterations and residuals. Measured on the cases (December 4): with the lower triangle mirrored, `rl_lock_penalty` takes 6 iterations in each of its last three time steps where FEBio takes 5, and `rl_lock_auglag_bfgs` differs from its first step of the lock on (15 against 16); with the matrix whole, `rl_lock_auglag_bfgs` takes 17 against 16. Only the upper triangle gives the skyline build's iterations in all five. On December 6 MJ made MKL Pardiso the baseline (it is FEBio's release solver and faster; the answers are the same): the term mirrors the lower triangle and the five references were remade with FEBio 4.13.0 built with Pardiso, which differ from the skyline ones by 1e-13 to 1.4e-9.
6. **Housekeeping that needs nothing in the term.** `Update()` only recomputes F and M for output; `PrepStep()` stores `LAGMULT` values; `Reset()` is called only by `FEModel::Reset`. An augmentation pass runs whenever the model has a nonlinear constraint, active or not, and augments only the active ones. The columns of a prescribed component go to the right-hand side with the full ke, not the stored triangle (`FELinearSystem.cpp`); a fixed one is dropped. alpha_f is below 1 only with generalized alpha (`rhoi` 0 to 1), which the rigid system does not build yet: the bodies of a lock have unknowns, so the coverage report refuses them there, and the lock with them. A lock without `joint_origin` or the axes takes zero for them, as FEBio's vec3d parameters do; with a zero basis (vec3d::unit leaves a zero vector as it is) the lock holds no rotation, in FEBio as here. `LAGMULT` is refused, and so are the two bodies.

**What was built (December 4, 2026).** One term per lock, after the rigid system in the term list (`RigidLockTerm`, `build_system`), with the steps of its declaration. A body that a lock joins has unknowns even where the input holds all six of its components (FEBio gives a prescribed component an equation number and moves the lock's stiffness on it to the right-hand side; without those columns `rl_lock_penalty` takes 6 iterations in every time step of the lock, FEBio 5). The load vector, FEBio's 12 x 12 matrix at alpha_f 1, the triangle as in item 5, the reaction as in item 4, `AUGLAG` through `Term.augment` with FEBio's tests, `auto_penalty` raising the penalties for good, and the multipliers and penalties kept from one time step to the next and not returned to when a step is cut (FEBio keeps them). The cases, `rl_lock_*` (`generate_clip.py`): a column of an elastic hex8 with a rigid hex8 on top (the arm) and a rigid hex8 apart (the base). Step 1 turns the arm about z by 0.35 and the base by 0.175; step 2 lets the arm go (six components open, a TARGET `rigid_moment` to zero), declares the lock, and turns the base on to 0.2625, so that every time step has something to solve (with the base held, once `auto_penalty` has made the lock stiff, the first correction of a time step is round-off and FEBio's relative displacement norm cannot be met). The lock pulls the arm toward the base's rotation, against the elastic block. Five forms: `penalty`; `auglag` (gaptol and angtol 1e-6, `auto_penalty`, full Newton: 12 augmentations, penalties raised to 7.848107e6 and 1.031819e7); `auglag_bfgs` (penalty 100, BFGS with 10 updates: 30 augmentations); `free_pair` and `free_pair_swapped` (the base free in step 2 as well, body_a and body_b swapped in the second). In every form FEBio's iterations in each time step, its augmentations and penalties, and its logged displacement and stress within 3.1e-12 of the largest value (CPU, December 4). One quirk of FEBio found on the way: with the base's nodes numbered 101 to 108 after 12 others, FEBio's log reports their displacement as zero though the body turns (the arm, which the lock pulls toward it, agrees with a turning base); numbered 13 to 20 they are logged as here. The cases number their nodes without gaps. `rj16` waits for the revolute and prismatic joints as terms (not built; the prescribed revolute joint is read as prescribed motion, section 4.5 and `constraints/rigid_parts.py`).

**Decision (MJ, December 4, 2026).** Follow FEBio: the lock is referenced to time zero as FEBio has it, with no lock referenced to the pose at activation. MJ's general rule: align with FEBio where possible.

## 15. The `rigid revolute joint` as a term (Handoff T, piece T4): built

**Why now.** The arms of the clip are turned by two revolute joints with a prescribed rotation (`Dilation_Mitral.feb`, step 1), and in the last stage of the procedure the arms are released and locked to the base. Read as prescribed motion (row 8d of [deviations.md](deviations.md)) the arms were geometry, and stage a of the mini clip (`mc_clip_a`) left FEBio's iterations from its first time step (11 and 17 there against 8 and 10; 6.8e-5 of the largest displacement). Following FEBio was the recommendation taken (MJ: "align with FEBio where you can"; "consult fable and then do what it recommends"): build the joint as FEBio's term, the arms bodies with unknowns, and drop the placement.

**FEBio's joint** (`FEBioMech/FERigidRevoluteJoint.cpp`, the same at 4.13.0 and at develop `a2a2bdac`). It is the lock of section 14 with another angle and other rotation blocks. The basis comes from `rotation_axis` e0 (default z) and `transverse_axis` (default x): e0 made a unit vector, e2 = unit(e0 x e1), e1 = e2 x e0; both bodies carry it from time zero, and the origins q_a0, q_b0 are taken from the centers of mass at time zero. The gap c, the force F = L + eps c, the moment M = U + ups ksi, the load vector, the reaction, the 12 x 12 matrix, the augmentations and `auto_penalty` are the lock's line for line. The angle vector:

| | ksi | Wba | Wab |
| --- | --- | --- | --- |
| without `prescribed_rotation` | 1/2 ea_0 x eb_0: the axis alone | 1/2 skew(eb_0) skew(ea_0) | 1/2 skew(ea_0) skew(eb_0) |
| with it | with q = Q_b Q_a^-1, a the rotation by theta(t) about ea_0 (`rotation` times its load curve), r = a q^-1: the axis of r times its angle (`quatd::GetAngle`, in [0, 2 pi]) | A, the rotation matrix of a | R, that of r |

(FEBio's blocks with the rotation are A (I tr Qa - Qa) / 2 and R (I tr Qb - Qb) / 2, with Qa and Qb the rotation from the alpha_f-interpolated orientation to the current one: the identity at alpha_f 1.) The `rotation` of the clip input is the angle of the base (`body_b`) relative to the arm (`body_a`). In the clip input `rotation_axis` and `transverse_axis` are both x: e1 and e2 are zero (vec3d::unit leaves a zero vector as it is), which the prescribed form never reads.

**Built.** `constraints/rigid_revolute.py`: `RigidRevoluteJointTerm`, a `RigidLockTerm` with `_gap` and `_rotation_blocks` of its own. `rigid_parts.py` reads the joint as a connector (`RigidRevoluteJoint`, listed by `rigid_locks`), and both of its bodies become bodies with unknowns, as for the lock. The reading that placed a body at the angle is gone, with its refusals (an axis that is not a coordinate axis, an origin away from the center of mass, a rotation about another axis, a joint on a joint). Refused where they would act: a prescribed `moment` (`m_Mp`), `force_damping`, `moment_damping`, `torsion_stiffness`, `LAGMULT`, a rotation that is not a number.

**Measured, December 4, 2026.** `bk_rigid_lid_joint` (augmented Lagrangian, `auto_penalty`, symmetric storage), rerun on the pinned build (FEBio 4.13.0, skyline): FEBio's iterations in its five time steps, its seven augmentation reports and the two penalties it raises, and its log within 4.0e-12 (until now held at 1e-6). `mc_clip_a` against FEBio develop: its iterations in each of the 20 time steps, its 46 augmentation reports with the six raised penalties, and its log within 3.2e-12 (displacements) and 2.7e-11 (stress) on CPU, 6.0e-12 and 5.7e-11 on a P100. Stage b (`mc_clip_b`, a second step with the pressure reversed and the clip moved until the second contact potential acts on the posterior arm), with the joints and with the arms turned by the input: FEBio's iterations in all 40 time steps, its 86 augmentation reports in order with the same raised penalties; the log within 1e-12 outside the times at which the strips pass through flat, where round-off grows to 6.7e-8 (displacement) and 9.3e-7 (stress) and decays again, as much as this code's CPU and P100 runs differ there. Stage c (`mc_clip_c`, a third step in which the joints close the arms and two `sticky` interfaces declared in the step, `gap_offset` 0.2 and `flip_secondary` 1, grasp the strips; without them FEBio's strips end 0.96 away): FEBio's iterations in all 60 time steps (61 with the arms turned by the input, where FEBio cuts one step and so does this code), its 130 augmentation reports with the same eight raised penalties, the third step within 1e-11 on CPU and on a P100. Stage d (`mc_clip_d`, the published step 4): every held component of the clip let go by a TARGET force or moment ramped to zero, each arm locked to the base (`rigid lock`, augmented Lagrangian, penalties 100, auto_penalty), the joints kept, the reversed pressure ramped off. Three findings shaped the case. (1) An interface declared in a step ends with its step in FEBio, so grasps declared in step 3 are gone in step 4; the case declares them in the model, as the published input does. (2) At the published clip density, 1e-7 (kg/mm^3 in the units of the input), FEBio develop's step 4 is not reproducible: four runs at 4 threads gave four different histories after its first time step, three failing; at 1 thread it is deterministic. The released clip has almost no inertia. With 1e-3 and with 8e-6 (a clip metal) it still differs between thread counts and fails; with 0.01 and more it completes with the same iterations at 1 and 8 threads. The case uses 0.01, a setting of this test and not a physical one (the arms still move by up to 0.42 when let go), with a single-threaded reference; it is not a continuation of the stored a to c, since the density changes the turning of the arms from time zero. This code takes FEBio's iterations in all 81 time steps, its 222 augmentation reports of joints and locks in order with the same 20 raised penalties, and the fourth step within 4e-12 (CPU and P100). At 1e-7 this code follows FEBio's first attempt of step 4 for 10 iterations (the Broyden update limit), then both diverge. (3) With the arms turned by `rigid_rotation` in place of the joints, FEBio fails in the first time step of step 4 at every density and thread count tried, and completes without the TARGET loads; the cause is not explained. An open observation about FEBio, not a limitation of this code; there is no stage d of that variant.

**A contact potential on a body with unknowns (piece T3).** The coverage report refused it until now ("not yet compared with FEBio on such a body"). Compared on `cp_strip_joined_block`: the strip and block of `cp_strip_moved_block` with the block free and turned into the strip by a revolute joint to a post that the input lifts. Two findings:

- **FEBio puts none of the contact potential's force on a rigid body.** `FEContactPotential::LoadVector` assembles with `FEGlobalVector::Assemble(lm, fe)`, which skips any negative equation number, and a node of a rigid body has one (`FERigidSolver::InitEquations` writes -LM - 2 there). `StiffnessMatrix` assembles with the nodes set, so the stiffness is carried to the body (`FERigidSolver::RigidStiffnessSolid`). `FEEdgeToSurfaceContactPotential::LoadVector` does the same. Followed: the contact potential terms drop their force on the nodes of the bodies with unknowns (`contact/in_run.py`, `add_force_off_rigid_nodes`). Without it the case leaves FEBio in the first time step with contact (4e-4 of the largest displacement); with it the residual of each iterate is FEBio's. It looks like an oversight in FEBio (the sticky interface assembles with the nodes and carries its force); question 31 of [open_questions.md](open_questions.md).
- **FEBio's symmetric formats keep different triangles.** With symmetric storage the case still differed by one iteration in three time steps. `SkylineMatrix::Assemble` keeps the entries with column >= row, `CompactSymmMatrix::Assemble` (MKL Pardiso, the solver of the develop references) those with row >= column; both `add` and `set` keep the upper. With the lower triangle mirrored for the joint the case takes FEBio develop's iterations in all 20 time steps (measured). Since December 6, 2026 every term follows Pardiso's lower triangle, as `sliding_pair.py` and `tied_elastic.py` did (question 32 of [open_questions.md](open_questions.md), closed). The stored case asks for a non-symmetric matrix, as the clip input does, where the question does not arise: FEBio's iterations in all 20 time steps, its log within 1.5e-12 and 7.2e-12 (CPU) and 1.5e-12 and 8.5e-12 (P100).

**Gradients.** A model with a revolute joint now has bodies with unknowns, which the adjoint refuses; until now its body was geometry and the gradient was taken (`tests/test_rigid_refusals.py`, `GradientTests.test_a_joint`).

## 16. Rigid bodies of shell elements (Handoff AG, piece AG3): built

December 6, 2026. Read from FEBio develop `a2a2bda`: `FEBioMech/FERigidShellDomain.cpp`, `FERigidBody.cpp` (UpdateMass, UpdateCOM, UpdateMOI), `FESolidDomainFactory.cpp` and the shell rules of `FECore/FEElementTraits.cpp`.

**What FEBio does.** A shell part of a rigid material is a `rigid-shell` domain (`FERigidShellDomain`; `rigid-shell-old` with the old shell formulation). It adds the displacement variable only, so its nodes have no shell unknowns. Its mass, center and inertia are integrated over the reference midsurface with the element's rule (FE_SHELL_TRI3G6, FE_SHELL_QUAD4G8), and `detJ0` is |dX/dr x dX/ds| times the thickness interpolated at the point. The rule has two levels through the thickness and the Jacobian no factor 1/2 for the thickness coordinate, so **the mass of a part is twice its area times its thickness times the density** (a 3 x 3 x 1 box surface of area 30, thickness 1, density 1: mass 60 in FEBio's log). The inertia is that of the midsurface points (no thickness term), moved to the body's center by the parallel axis rule as for solids. A part without a thickness has m_h0 0 and no mass. Question 39 of [open_questions.md](open_questions.md) asks whether the factor 2 is intended; it is followed here.

**What is built.** `constraints/rigid_parts.py`: `_shell_quadrature` gives the points, shape functions and weights of a tri3 or quad4 rigid shell part by FEBio's rule, and `mass_properties`, `volume_centroid` and the nodal mass of a body force use it, so a rigid shell part enters a body with unknowns, a body the input moves, or a body of solid and shell parts. `center_of_mass` of the material overrides the center as for solids. The field table gives a rigid shell node no shell displacement (`discretization/fields.py`), and a rigid shell part sharing nodes with solids is not taken for a shell-solid interface (`compiled.py`: FindSSI looks at SSI shell domains only).

**Refused.** A rigid shell part that moves and shares a node with a deformable shell: FEBio clamps the director there (the "clamped shell nodes" above), not built. A rigid shell part that turns with no thickness and no `center_of_mass`: no volume (FEBio would give it zero mass and a center at the origin).

**Contact on its surface.** Checked with the contact potential (the rigid shell as the secondary) and `sticky` (the arm surfaces as the primary, `flip_secondary` and `gap_offset` as the clip has them). A facet of a shell part has the orientation of its node order: FEBio's surface normal and the side of `gap_offset` follow the facet as written, and so does this code. The cases below build each shell facet from an outward hex8 face, so the side is the one the solid arm had.

**Cases** (`references/small_problems/generate_rigid_shells.py`, references of FEBio develop `a2a2bda`, `tests/test_rigid_shells.py`): inputs of `generate_clip.py` with a rigid hex8 part replaced by the tri3 shell of its outer surface, thickness 1 (a placeholder) and the material's density. `rs_strip_moved_shell` (moved and turned by the input, against a strip under a contact potential), `rs_strip_joined_shell` (a body with unknowns turned by a revolute joint), `rs_strip_joined_mixed` (the hex8 block and its tri3 shell as one body), and `rs_clip_a` to `rs_clip_d`, the mini clip with its arms as tri3 shells through its four stages (dynamic with mass damping, revolute joints, a contact potential on the posterior arm, sticky grasps, the release with locks and `TARGET` loads).

| Case | Iterations (here = FEBio) | Logged displacement and stress, of the largest value |
| --- | --- | --- |
| `rs_strip_moved_shell` | 162 | 1.5e-12, 9e-12 |
| `rs_strip_joined_shell` | 165 | 1.6e-12, 1.1e-11 |
| `rs_strip_joined_mixed` | 165 | 1.6e-12, 1.3e-11 |
| `rs_clip_a` | 102 | 2.3e-12, 1.8e-11 |
| `rs_clip_b` | 254 | 4.1e-8, 5.8e-7 |
| `rs_clip_c` | 455 | 3.7e-8, 2.0e-8 |
| `rs_clip_d` | 508 | 7.1e-9, 3.8e-9 |

On CPU and a Quadro RTX 8000 alike (the largest of the two in the table). The mass, center and inertia of every body agree with the values FEBio logs at the start to the six digits it prints.

**For the clip geometry (Handoff AA, decision for MJ).** A clip surface from SlicerHeart can go into an input as rigid tri3 parts that FEBio also reads, with no tetrahedral fill. Its thickness and density then set the mass and inertia by FEBio's rule above; with `center_of_mass` given, they matter in dynamic steps only. The clip generator is not changed until MJ decides.

**FEBio's suite.** `ri09` and `sh01`, each with a rigid quad4 shell part, now run and take FEBio's steps and iterations, with the solution norm within 5.1e-12 and 1.9e-12 (`tests/test_febio_suite.py`, EXACT). `sh16`, `sh42` and `sh44` stay refused: their rigid shells share nodes with deformable shells (clamped directors).

**Gradients.** None new: a rigid shell part adds mass properties to a body, computed once on the host, as for solid parts. A body with unknowns is refused by the adjoint, as before.

## 17. Pieces around the clip (Handoff AG, piece AG4): built December 6, 2026

Cases in `references/small_problems/generate_clip_adjacent.py`, tests in `tests/test_clip_adjacent.py`, against FEBio develop `a2a2bda` (MKL Pardiso) unless noted, on CPU and a Quadro RTX 8000.

**Static and dynamic steps in one run (4b).** FEBio's rigid solver updates a body by Newmark in every step (`FERigidSolverNew::UpdateRigidBodies`), a static one included, with the step's own `beta` and `gamma` (0.25 and 0.5 unless the static step gives others); there the rate of the angular momentum is its own, (h - h_p) / (gamma dt) + dh_p (1 - 1 / gamma), since `InertialForces` is not called. The nodes of a body get only the predictor in a static step. A dynamic step after a static one starts from the body's velocities, with no initial accelerations solved (as for the nodes, decision ST4 of [steps.md](steps.md)). Built in `rigid_system.py` (`update`, `enter_dynamic`), with the translation of the center kept on the term and in the restart data. The refusal of the mix is removed.

| Case | What it has | Agreement | Iterations |
| --- | --- | --- | --- |
| `rb_lid_static_dynamic` | The lid of `bk_rigid_lid_target`: moved in a static step, let go under `TARGET` loads in two dynamic ones | 1.3e-12 | 83, FEBio's |
| `rb_lid_dynamic_static` | Moved in a dynamic step, x and the rotation about z open in a static step after it | 2.6e-12 | 23, FEBio's |

With the `TARGET` loads in a static step after a dynamic one FEBio stops on a negative Jacobian in the first time step (the loads start from a reaction that holds the inertia of the dynamic step), and this code stops at the same time; so do both on the three-step lid with its last step static (no convergence at time 2.2, and 2.05 with 20 time steps). No case of that kind has a reference.

**`rigid_force` of load_type `FOLLOW` (4g).** `FERigidBodyForce::LoadVector`: the force along its axis in the body's frame, turned by the current rotation, on the three translations of the body; no stiffness, as in FEBio. A follower moment stops FEBio in `FERigidBodyMoment::Init` ("Follower moments are not supported.") and is refused with that message. `rb_lid_follow`: the lid turned by 0.15 about z in step 1 and held there, x and y open in step 2 under a follower force along x: 3e-12, FEBio's 22 iterations (FEBio's result with `LOAD` differs by 1e-2). The rigid types `follower force` and `follower moment` (`FERigidFollowerForce`) are other entries and are not read.

**Initial velocities (4h).** `initial_rigid_velocity` and `initial_rigid_angular_velocity` (`FERigidBodyVelocity`, `FERigidBodyAngularVelocity`): the body starts with v, w and h = J0 w, set when the model is activated, before the initial accelerations (`FEModel::Activate`). What the building found: in a dynamic step FEBio's `ExternalForces` includes the inertial forces of the bodies, so the force of the initial accelerations holds the gyroscopic moment -w x h of a body spun about an axis that is not principal, and the rate dh = w x h it sets stays on the body as the rate of the last state of the first time step and enters the mass block of that solve (`RigidMassMatrix` at time zero, with W, H and DH). Without it the run differed by 2e-6 from the first time step. Read for a body with unknowns; refused on a body kept as geometry (its velocity would show only in the rigid velocity outputs) and when declared in a step.

| Case | What it has | Reference | Agreement | Iterations |
| --- | --- | --- | --- | --- |
| `rb_spin_initial` | `rb_spin` (ramped loads, symmetric stiffness) with both initial velocities | FEBio 4.13.0, skyline (`febio/`) | 5.1e-13 | 59, FEBio's |
| `rb_spin_initial_from_zero` | `rb_spin_from_zero` (non-symmetric) with both | FEBio develop | 2.7e-12 | 86, FEBio's |

**The triangle of the rotational mass block depends on the build.** Section 13 found that FEBio keeps the upper triangle of this block where the stiffness is symmetric; that was FEBio 4.13.0 with the skyline solver. `CompactSymmMatrix::Assemble` (MKL Pardiso) keeps row >= column, the lower triangle, in the steps and in the solve of the initial accelerations: against FEBio develop the lower triangle gives `rb_spin` to 2.4e-12 where the upper gives 1.9e-9, and `rb_spin_initial` FEBio's 57 iterations to 5e-13 where the upper gives 59 to 3e-8. MJ's decision (December 6, 2026): MKL Pardiso is the baseline, since it is FEBio's release solver and faster, and the answers are the same. The term mirrors the lower triangle, as do the lock and the joint, and the eleven references of rigid cases with a symmetric stiffness and a dynamic step or a connector were remade with FEBio 4.13.0 built with Pardiso (`~/febio/build-mkl`, e4df3f8): they differ from the skyline ones by 1e-13 to 2.6e-8 (`rb_spin_initial`), and the iterations change by a few in some (question 32, closed).

Not built here: the pieces of AG4 in contact; `rigid` node sets declared in a step (4a) are section 18 (sections of [contact.md](contact.md)).

## 18. A `rigid` node set declared in a step (Handoff AG, piece 4a): built

**FEBio** (`FEBioMech/FERigidNodeSet.cpp`, develop `a2a2bdac`). The boundary condition `rigid` is a step component. `Activate`, called from `FEAnalysis::Activate` when its step starts (from `FEModel::Activate` at time zero for a condition of the model), gives each node of the set the body (`m_rid`) and keeps where the node is then in the reference frame of the body, `m_ra = r0 + R^T (x - r)`, with r0, r and R the reference position, the position and the rotation of the body as the step before left them. From then on `FERigidSystem::UpdateMesh` places the node at `r + R (m_ra - r0)`, and the rigid solver writes its displacement, so a node taken in a later step keeps the offset it has and does not jump to its reference offset. The node has no equation while it is tied (`FERigidSolver::InitEquations`, called again for every step by `FEAnalysis::InitSolver`), and what is assembled on it goes to the body. `Deactivate`, when the step ends, sets `m_rid` to -1 and nothing else: the next step numbers the node's equations again and it goes on from the displacement it has. In a dynamic step the velocity and the acceleration of every node, tied or not, are Newmark's from its positions (`FESolidSolver2::UpdateKinematics`), so they carry through the step boundary in both directions. With `clamp_shells` (hidden, on by default) a shell node also has its back face follow the body.

**Built.** `rigid_parts.step_ties` reads the conditions of the steps (`StepTie`: body, step, nodes).

- *A body kept as geometry* (fixed, or moved by the input). The nodes are prescribed in the step of the condition and are ordinary entries in the others (`FieldTable.tied`, one `RigidPrescribed` per condition with its step). `FieldTable.tie` is `Activate`: it takes `m_ra` from the displacement at the start of the step and the motion of the body at the end of the step before. The target of a node is then `d + c + Q (m_ra - c) - X`, and the increment of the first right-hand side is taken with the arm `m_ra - c` (`rigid_first_increments`).
- *A body with unknowns.* The nodes are dependent entries of the rigid system's `Reduction` throughout, as section 5.3 proposed: in the step of the condition they are DEPENDENT in the field table and follow the body from the arm `R^T (x - r)` taken at the start of the step (`RigidSystem.tie_nodes`, with the orientation of the last converged state); in the other steps they have `own` = 1, zero matrices on their links and are left alone by the update of the nodes (`Reduction.set_own`, a flag per node in the two kernels). The carried blocks are laid out once for every step (`own_in_some_step`) and hold zeros where the node is free. A system without such a condition has the layout, the arrays and the arithmetic it had.
- *A continued run* takes the places again from the state it starts from, where a tied node follows its body (the same place to round-off), so the restart record holds nothing new.

`run` calls both where a step starts, after the terms of the step are activated. `clamp_shells` is accepted as a setting, since shell nodes are refused whatever it says.

**Refused, with the reason** (`rigid_parts.step_tie_problem`, the coverage report): nodes that are nodes of a rigid body already (FEBio would hand them over and leave them with no body when the step ends); nodes that conditions of steps tie to two different bodies, or twice in one step; nodes a prescribed condition holds in the step of the tie; shell nodes, as for a condition of the model; a contact interface of any type with a surface, or an edge contact with an edge, on nodes that a step ties to a body with unknowns (the contact potential drops its force on the nodes of a body, section 15, and would have to by step; not compared).

**Measured, December 6, 2026** (`tests/test_rigid_nodes_in_step.py`; inputs from `generate_rigid_nodes_in_step.py`, references FEBio develop `a2a2bdac`). Each case is `bk_rigid_tied_nodes` in two steps of five time steps. In all eight this code takes FEBio's iterations in every time step, and the logged displacement of every node and stress of the block agree within 5e-12 of the largest value, on CPU and on a Quadro RTX 8000.

| Case | What it holds | Iterations |
| --- | --- | --- |
| `rn_grab_moved` | Step 1: the lid is moved and turned by the input and a nodal force displaces the upper face of the block. Step 2: the face is tied to the lid, which goes on. A body kept as geometry takes displaced nodes while it is displaced and turned | 30 |
| `rn_grab_free` | The same with the rotation of the lid open in step 2: a body with an unknown | 41 |
| `rn_release_moved` | The face tied to the moved lid in step 1, free under a nodal force in step 2 | 32 |
| `rn_release_free` | The same with the rotation of the lid open while it holds the face | 42 |
| `rn_grab_moved_dynamic`, `rn_grab_free_dynamic`, `rn_release_moved_dynamic`, `rn_release_free_dynamic` | The four with both steps dynamic | 27, 41, 36, 45 |

`ms04` of FEBio's test suite (two rigid plates joined by an elastic bar, dynamic; the bar is tied to the lower plate, which falls with its z translation open, by a condition of step 1, and let go in step 2): the suite's 40 time steps and 205 iterations, and its norm within 2e-12. One point about that norm: FEBio's solution vector starts every step from the displacements of the nodes (`FESolidSolver2::Init` zeroes `m_Ut` and gathers it from the mesh), so the equation of a body holds its displacement since the start of the step. The stored norm, 3.6602, is met with the z translation of the plate counted from the start of step 2; with its total it is 3.8528. The displacement itself is not affected.

Also tested: a run continued from a state inside each step and a system run twice give the full run; the refusals above; `Reduction.set_own`.

**Gradients.** None new. Tied to a body with unknowns the nodes are dependent entries, which the adjoint refuses (section 8). Tied to a body kept as geometry in the first step they are prescribed nodes whose targets depend on the input alone, as for a condition of the model. In a later step their targets depend on the state the step starts from, a dependence on an earlier state that the adjoint does not follow: refused with that reason (`FieldTable.tied_in_a_later_step`), like a prescribed condition with `relative` declared in a later step.
