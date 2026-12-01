# Beams: FEBio's `linear-beam`

Design note, November 30, 2026 (v0.3). Sections 1 to 8 were written before the code, as a record of the plan; sections 9 and 10 say what is built and measured since. The static and the dynamic element are built.

**Scope.** FEBio's geometrically exact beam (`FEElasticBeamDomain`, `FEElasticBeamMaterial`) on line2 and line3 elements, static and dynamic, with the boundary conditions and outputs the four suite inputs `bt02` to `bt05` use. It is the frame-wire element of the device path. [elements.md](elements.md), section 9, reserved the place.

**What this rests on.** FEBio's source at `e4df3f8`, read in full for this note: `FEBioMech/FEElasticBeamDomain.cpp`, `FEElasticBeamMaterial.cpp`, the beam parts of `FESolidSolver2.cpp` (`UpdateKinematics`, `UpdateIncrements`, `Update`), `FEFixedRotation.cpp`, `FEPrescribedRotation.cpp`, and the beam plot variables of `FEBioMechPlot.cpp`. The suite inputs `bt02` to `bt05` at `986005f`, and the coverage report of each (section 2).

## 1. Summary

- **A beam node has two entries of the field table**: `displacement` and `rotation`, each a 3-vector. The matrix keeps its 3x3 blocks; an element of n nodes has (2n)^2 of them. Nothing about the solver changes for that.
- **The rotation is not updated by addition.** FEBio keeps the rotation of the cross section at the integration points, as a quaternion, and updates it by the exponential map of the interpolated increment of an iterate. The nodal rotation vector is a by-product. So the domain has history, and the Newton loop must tell it about every iterate. This is the one structural addition: a hook `Term.incremental_update`.
- **The result depends on the iterates.** Interpolating rotation increments and composing them is not the same for two different sequences of increments that end at the same nodal values. FEBio's result is the one of its own sequence. With the same Newton strategy the iterates here are FEBio's to round-off, and the comparison with the suite's stored values holds this; with another strategy the result differs at the level of the discretization error of that interpolation.
- **Gradients are not built for a beam.** The state of a converged time step depends on the iterates that led to it, not only on the equilibrium equations, so the adjoint of one state is not the derivative of the run. The domain says so (`adjoint_ready` False) and exposes no parameter yet (section 6).

## 2. What the suite inputs need

From the coverage report on `main` and the inputs.

| Need | bt02 | bt03 | bt04 | bt05 |
| --- | --- | --- | --- | --- |
| `BeamDomain` of type `linear-beam` with material `linear-beam` | line2, 5 elements | line3, 2 | line3, 4 | line3, 4 |
| `zero rotation` (`u_dof`, `v_dof`, `w_dof`) | yes | yes | yes | yes |
| `nodal_load` on a rotation component (`dof` `w`): a moment | yes | yes | | |
| `prescribed rotation` (`dof`, `value` with a load curve), declared in a step | | | two steps | |
| Load controller of type `math` | | | two | |
| Dynamic analysis: beam mass, angular velocity and acceleration | | | yes | yes |
| Plot variables `beam stress`, `beam stress couple`, `beam strain`, `beam curvature`, `rotation`, `nodal acceleration` | first four | first four | all, and `stress` | all, and `stress` |

`bt02` and `bt03` are a cantilever rolled up by an end moment. `bt04` is a flexible arm spun about its base by a prescribed rotation; `bt05` a cantilever under a transverse end load, dynamic.

## 3. What FEBio does

| Item | FEBio |
| --- | --- |
| Unknowns | Displacement (`x`, `y`, `z`) and rotation (`u`, `v`, `w`) at each node. The rotation components are a rotation vector |
| Elements | line2 and line3 (`FE_BEAM2G2`, `FE_BEAM3G2`), two Gauss points each. An element is taken to be straight in the reference configuration: its length is the distance of its first two nodes, which are its ends, and dS/dr is L0 / 2 |
| Local frame | `Init`: E3 along the element; E2 = E3 x (0, 1, 0) if E3 is within 60 degrees of x, else E3 x (1, 0, 0), normalized; E1 = E2 x E3 |
| Strain measures | At a point with rotation R (a quaternion) and G0 = dx/dS: Gamma = R^T G0 - E3 and Kappa = R^T k, with k the spatial curvature |
| Material | N = Q diag(G A1, G A2, E A) Q^T Gamma, M = Q diag(E I1, E I2, G (I1 + I2)) Q^T Kappa with Q = [E1 E2 E3]; spatial t = R N, m = R M |
| Internal force | Node a: force integral of G_a t, moment integral of (G_a m - H_a G0 x t), with G_a = dH_a/dS |
| Stiffness | Material part Xi_a c Xi_b^T with c the spatial tangent, and a geometric part from t, m and G0. Not symmetric away from equilibrium |
| Rotation update | `IncrementalUpdate(ui, final)`: the nodal rotation increments of the iterate are interpolated to the point, dr and its derivative dr/dS. R = exp(dr) R_i R_p, where R_p is the rotation at the last converged time step and R_i what the accepted iterates of this time step have added. The curvature is k = T(dr) dr/dS + exp(dr) k_n exp(dr)^T, with k_n the curvature at the last accepted iterate. With `final` the point keeps R_i and k_n |
| When it is called | `Update(ui)` calls it with `final` false, for a trial step (the line search evaluates several). `UpdateIncrements`, after the step is taken, calls it with `final` true |
| Prescribed rotation | A node with all three rotation components constrained takes, in the first iteration of a time step only, the increment from its old to its new rotation vector: log(Q_p^T Q_t) |
| Nodal rotation | Static: within a time step the increments are composed as rotations (`UpdateIncrements(Ui, ui)`) and the nodal value is the total before the time step plus that. When a time step has converged, the total is itself composed with the increment of the time step, through quaternions (`UpdateIncrements(m_Ut, m_Ui)` in `Quasin`). The value FEBio plots is the one before that last composition; the next time step starts from the one after. FEBio's rotation vector of a quaternion has an angle in [0, 2 pi] and keeps the quaternion's sign, so a total turn theta between 2 pi and 4 pi becomes theta - 4 pi: the two values differ once a node has turned by more than a full turn (section 9) |
| Dynamics | Translational inertia rho A a. Rotational: the rate of angular momentum I alpha + w x I w with I = R I0 R^T, I0 = rho (I1 E1E1 + I2 E2E2 + (I1 + I2) E3E3). Angular velocity and acceleration are nodal variables, updated in material form by Newmark from the rotation increment of the time step and stored in spatial form |
| Mass matrix | Translational: rho A H_a H_b / (beta dt^2). Rotational: a matrix of the point (not a number times the identity) built from R, R_p, the angular velocity and acceleration and the tangent of the exponential map |

## 4. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| Field table | A third variable, `rotation`, at the nodes of beam parts, with components `u`, `v`, `w`. `zero rotation` and `prescribed rotation` join the conditions the replay of activation reads | The table was built for it (`UPDATE_RULE`). FEBio's names |
| The value of a rotation entry | FEBio's nodal rotation vector, by FEBio's rule: within a time step the increments are composed as rotations, and the result is added to the value at the start of the time step | It is what FEBio plots, what a prescribed rotation sets, and what the suite's solution norm counts |
| History in the State | Per integration point: R_p, R_i, k_n, and the current R and k, held by the domain and committed with the time step, as `Term.commit` and `rollback` already provide for | FEBio keeps exactly these. A State then needs the domain's history to be evaluated again, which the adjoint does not have (section 6) |
| The hook | `Term.incremental_update(du, final)`, called by the Newton loop where FEBio calls `IncrementalUpdate`: with `final` false before every evaluation of the residual at a trial increment, with `final` true when an increment is accepted. A no-op for every other term | The rotation at a point is a function of the sequence of increments, not of the nodal values |
| Prescribed rotation | The first iteration of a time step passes the increment of the prescribed nodes, as a rotation, with the first increment | As FEBio. The solver already treats the first iteration apart for prescribed displacements |
| Kernels | One kernel per pass over (element, point): update of the point rotations; strains and resultants; residual; stiffness blocks. line2 and line3 share them, with the number of nodes as a dimension | One launch per batch. Double precision |
| Parameters | The eight material numbers in a device array, not yet exposed as parameters of the system | Section 6 |
| Outputs | `beam stress` (t), `beam stress couple` (m), `beam strain` (Gamma), `beam curvature` (Kappa), `rotation`, `nodal acceleration`, in the output registry | The inputs request them |
| Load controller `math` | A small expression evaluator for a function of `t`, on the host, for `bt04` | Load curves are evaluated on the host today |

**Not followed from FEBio:** nothing in the mechanics. The element is taken as FEBio has it, including the straight reference geometry and the non-symmetric stiffness, so the non-symmetric solve is used.

## 5. Line2 and line3

Shape functions on r in [-1, 1]. line2: H = ((1 - r) / 2, (1 + r) / 2). line3 in FEBio's node order (the two ends, then the middle): H = (r (r - 1) / 2, r (r + 1) / 2, 1 - r^2). Two Gauss points at r = -1/sqrt(3) and 1/sqrt(3), weight 1, for both.

## 6. Gradients

A converged state of a beam is not a function of the nodal values alone: the rotations at the integration points carry the history of the iterates. Two consequences.

- **The adjoint of one state is not exact.** K^T lambda = dJ/du with dR/dp from a reverse pass assumes R(u, p) = 0 defines u. Here R reads the point rotations, which depend on p through every earlier iterate.
- **A sweep over time steps would need the sensitivities of the point history**, as a material with history would (which [sensitivity.md](sensitivity.md) lists as not implemented).

So the beam domain is marked not ready for the adjoint, the same mark sticky contact has, and exposes no parameter. What is checked instead is the tangent: the stiffness against central differences of the residual in the increment of an iterate, which is the derivative FEBio's Newton iteration uses. A route to gradients that does not need the history, kept for later: a formulation whose point rotation is interpolated from nodal rotations (not FEBio's element), offered as a second form beside FEBio's in the way the contact potential has two.

## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| BM1 | Where the point history lives | (a) In the domain, committed per time step. (b) In the State | (a) now, since `Term.commit` exists; (b) when a State must be evaluated again on its own (gradients, restarts) | Warp team, Steve |
| BM2 | A form of the beam with gradients | (a) None; FEBio's element only. (b) A second form with nodal rotations interpolated, beside FEBio's | (a) now. (b) if the frame wire is to carry design variables | MJ, Jeff |
| BM3 | The initially straight element | (a) As FEBio. (b) Curved reference geometry for line3 | (a): FEBio is the reference. A curved wire is then a chain of straight elements | Steve |

## 8. Verification

| Check | What it holds |
| --- | --- |
| One integration point | Strain measures, resultants and moments for a given rotation and stretch, against the closed forms of section 3 |
| Rigid motion | A rigid rotation and translation of an element, applied as increments, leaves Gamma, Kappa and the internal force at zero |
| Tangent | The stiffness against central differences of the residual in the increment of an iterate, at a deformed state |
| `bt02`, `bt03` | Suite: steps, iterations and solution norm against the suite's stored values; nodal displacement and the beam plot variables against a FEBio 4.13.0 plot file made from the same input |
| `bt04`, `bt05` | The dynamic element: `bt05` as above; `bt04` as far as it can be held (section 9) |

## 9. What is built and measured

November 30, 2026. Static steps.

**Built.**

| Piece | Where |
| --- | --- |
| The element: frames, shape functions, point update, strains and resultants, residual, stiffness blocks, one kernel each over the elements | `elements/beam_domain.py` |
| `rotation` in the field table; `zero rotation` and `prescribed rotation` in the replay of activation and in the coverage report; a moment as a `nodal_load` on `u`, `v` or `w` | `discretization/fields.py`, `model/activity.py`, `compiled.py`, `loads/nodal_load.py` (unchanged: it reads the component table) |
| The hooks: `Term.begin_time_step`, and `incremental_update` called for every increment tried and for the one taken | `assembly/system.py`, `solvers/nonlinear/newton.py` |
| FEBio's nodal rotation: composed within a time step, and the composed total a time step starts from (`State.rotation_total`) | `solvers/nonlinear/newton.py`, `elements/beam_domain.py` (`compose_rotation_vectors`) |
| Plot variables `rotation`, `beam stress`, `beam stress couple`, `beam strain`, `beam curvature`; line3 in the plot file writer | `output/registry.py`, `io/xplt.py` |

**Where FEBio's behavior was not what sections 1 to 8 expected.**

- *The nodal rotation is folded at the end of a time step.* Section 3 has the rule as found. On `bt02`, whose tip turns by two full turns, FEBio's plot file shows a node at 6.272 after five time steps, 7.526 after six (the sum) and -3.786 after seven: the total the seventh time step started from was 7.526 - 4 pi. The solution norm the suite stores is that of the folded totals. Both are followed. The mechanics do not read these values: the cross sections have their own rotations.
- *`beam strain` and `beam curvature` are written in the current frame*: R Gamma and R Kappa (`FEPlotBeamStrain`, `FEPlotBeamCurvature`), not the material measures.
- *FEBio's skyline solver does not take the beam.* The stiffness is not symmetric, and the build without MKL that the other references were made with stops with "The selected linear solver does not support the requested matrix". The beam references are from a build of the same commit with MKL (Pardiso).

**Measured.** FEBio 4.13.0 at `e4df3f8`, built with MKL 2024.2; double precision here; CPU and a GPU (Tesla P100).

| Case | Result |
| --- | --- |
| One point, rigid motion, a trial increment that is not kept (`tests/test_beam.py`) | Strains, forces and moments equal the closed forms to round-off for line2 and line3. Three rigid rotations about different axes, applied as increments, leave strains, resultants and internal forces at zero (1e-13) |
| Tangent (`tests/test_beam.py`) | The stiffness equals central differences of the residual in the increment of an iterate to 1e-7 of its largest entry, at a deformed state away from equilibrium, where it is visibly not symmetric |
| `bt02` (five line2, an end moment that rolls the beam up twice) | Steps 10, iterations 40, as FEBio; solution norm within 3e-13 of the suite's stored value. Against a FEBio run of the same input: displacements to 5e-12; `rotation`, `beam stress`, `beam strain`, `beam curvature` equal to FEBio's plot file in single precision |
| `bt03` (two line3, rolled up once) | Steps 5, iterations 20, as FEBio; norm within 2e-13. Plot variables as for `bt02`, with `beam stress couple` |
| `bm_cantilever_3d` (added: a line2 and a line3 cantilever bent and twisted out of plane, tips turned by 0.8 radian about changing axes) | 40 iterations, as FEBio; displacements to 3e-12 of the largest; the nodal rotation and the four beam variables of both parts to single precision of FEBio's plot file (`tests/test_beam_febio.py`) |

**Not built.** Parameters and gradients (section 6). Dynamic steps: section 10.

## 10. Dynamic steps: what is built and measured

November 30, 2026.

**Built.**

| Piece | Where |
| --- | --- |
| Translational mass, rho A H_a H_b between the displacement entries of an element, as one number per block like every other domain's mass; zero where a rotation entry is involved | `BeamDomain.mass_coefficients` |
| The rate of angular momentum of the sections, I alpha + w x I w with I = R I0 R^T, as a moment at the rotation entries, and FEBio's tangent of it (`ElementMassMatrix`, M22) in the rotation blocks | `elements/beam_domain.py`, `_inertial_residual`, `_inertial_stiffness` |
| The angular velocity and acceleration of a beam node: the `v` and `a` of its rotation entry, in spatial form, updated by FEBio's Newmark rule on the rotation increment of the time step in the material frame | `analysis/dynamics.py`, `_rotation_kinematics` |
| The nodal rotation in a dynamic step: the rotation vector of exp(r) Q_n, where a static step adds; the increment r of a node whose rotation is prescribed is from its old to its new vector | `solvers/nonlinear/newton.py`, `_dynamic_rotations` |
| Initial accelerations: the rotational inertia in the mass matrix of the solve (at rest, I0 H_a H_b), and the angular accelerations of that solve not kept, as FEBio keeps only those of the displacement | `System.mass_matrix`, `BeamDomain.add_initial_mass_blocks`, `analysis/dynamics.py` |
| The load controller of type `math`: a function of `t`, parsed into a syntax tree of which only numbers, `t`, `pi`, the four operators, the power and thirteen functions are evaluated; `var` entries are refused | `model/math_expression.py` |
| Plot variable `nodal acceleration` | `output/registry.py` |

**Where FEBio's behavior needed attention.**

- *The mass of a beam is not all "a number times the identity".* The rotational part is a full matrix that depends on the state, so it could not go into the system's mass coefficients. It is the domain's own, in its residual and its tangent, and the system's mass acts on the displacement entries only.
- *A dynamic step sets the nodal rotation by composition* (the rotation vector of exp(r) Q_n), where a static step adds the increment of the time step to the total before it.
- *FEBio's plot file has zero acceleration in the state at time zero*: it is written before the initial accelerations are solved for. The output of that state follows the file; the State keeps the accelerations.
- *FEBio does not keep the initial angular accelerations.* `InitAccelerations` solves for all components and stores those of the displacement and of the shell displacement.

**Measured.** FEBio 4.13.0 at `e4df3f8` with MKL; CPU and a Tesla P100.

| Case | Result |
| --- | --- |
| Mass and inertial force of one element; rigid spin; the angular update (`tests/test_beam.py`) | The translational mass sums to rho A L0 and is the textbook L / 6 (2 1; 1 2) for line2. A rigid spin with any w and alpha gives nodal moments that sum to -L0 (I alpha + w x I w), shared by the shape functions, and no force. About one axis the angular update is Newmark's on the angle; in general it is FEBio's formulas in the frame of the node |
| `bt05` (four line3, a transverse end load, 100 dynamic steps) | Steps 100, iterations 299, as FEBio; solution norm within 7e-13 of the suite's stored value. Against a FEBio run of the same input: displacements and velocities to 5e-12 |
| `bm_spun_arm` (added: four line2 turned about the base by a `prescribed rotation` on a `math` controller, 2 radians in 200 steps, with a force out of the plane of the spin from time zero) | 587 iterations, as FEBio; displacements and velocities to 2e-12 of the largest; velocity, acceleration, rotation and the four beam variables to single precision of FEBio's plot file (`tests/test_beam_febio.py`) |
| `bt04` (four line3 spun through two steps, 3600 time steps) | Runs its 3600 steps in 10237 iterations (the suite's stored count is 10282; a FEBio run with MKL takes 10383). Against that FEBio run the displacements agree to 3e-12 through t = 12, to 7e-8 at t = 15, and no longer at the end, t = 18: the last third of the motion amplifies round-off, and the two FEBio builds do not agree there either. The stored norm is therefore not compared; the stable part of this motion is what `bm_spun_arm` holds |

**Not checked.** The tangent of a dynamic step against finite differences: the check of section 8 is for the static stiffness. That the iteration counts are FEBio's on `bt05` and `bm_spun_arm` is the evidence that the dynamic tangent is FEBio's. A body force on a beam acts through the row sums of the translational mass, as for the other domains, and has no case of its own.
