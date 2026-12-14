# Beams: FEBio's `linear-beam`

Design note, November 30, 2026 (v0.3). Sections 1 to 8 were written before the code, as a record of the plan; sections 9 and 10 say what is built and measured since. The static and the dynamic element are built. Sections 11 to 13 (December 2, 2026; on `main` since December 3) add a fiber-integrated section, a two-node beam that carries gradients (`invariant-beam`), contact of an edge with a surface, and the first steps toward a beam-based device.

**Scope.** FEBio's geometrically exact beam (`FEElasticBeamDomain`, `FEElasticBeamMaterial`) on line2 and line3 elements, static and dynamic, with the boundary conditions and outputs the four suite inputs `bt02` to `bt05` use. It is the frame-wire element of the device path. [elements.md](elements.md), section 9, reserved the place.

**What this rests on.** FEBio's source at `e4df3f8`, read in full for this note: `FEBioMech/FEElasticBeamDomain.cpp`, `FEElasticBeamMaterial.cpp`, the beam parts of `FESolidSolver2.cpp` (`UpdateKinematics`, `UpdateIncrements`, `Update`), `FEFixedRotation.cpp`, `FEPrescribedRotation.cpp`, and the beam plot variables of `FEBioMechPlot.cpp`. The suite inputs `bt02` to `bt05` at `986005f`, and the coverage report of each (section 2).

## 1. Summary

- **A beam node has two entries of the field table**: `displacement` and `rotation`, each a 3-vector. The matrix keeps its 3x3 blocks; an element of n nodes has (2n)^2 of them. Nothing about the solver changes for that.
- **The rotation is not updated by addition.** FEBio keeps the rotation of the cross section at the integration points, as a quaternion, and updates it by the exponential map of the interpolated increment of an iterate. The nodal rotation vector is a by-product. So the domain has history, and the Newton loop must tell it about every iterate. This is the one structural addition: a hook `Term.incremental_update`.
- **The result depends on the iterates.** Interpolating rotation increments and composing them is not the same for two different sequences of increments that end at the same nodal values. FEBio's result is the one of its own sequence. With the same Newton strategy the iterates here are FEBio's to round-off, and the comparison with the suite's stored values holds this; with another strategy the result differs at the level of the discretization error of that interpolation.
- **Gradients are not built for FEBio's beam** (the `invariant-beam` of section 12 has them). The state of a converged time step depends on the iterates that led to it, not only on the equilibrium equations, so the adjoint of one state is not the derivative of the run. The domain says so (`adjoint_ready` False) and exposes no parameter yet (section 6).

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
| BM2 | A form of the beam with gradients | (a) None; FEBio's element only. (b) A second form with nodal rotations interpolated, beside FEBio's | **(b), taken December 2, 2026** on MJ's word (superelastic beams for self-expanding valves and occluders, differentiable): section 12. Not discussed with Jeff, so open to review | MJ, Jeff |
| BM4 | The rotation rows of the invariant beam: moments (conjugate to spins) or generalized forces conjugate to the rotation vectors | (a) Moments, as built: a nodal moment of the input is used as it is; the tangent is not symmetric. (b) Conjugate to the rotation vectors: the gradient of an energy, a symmetric tangent, a line search that holds; an applied moment is converted | **(b), taken December 2, 2026** (section 12): symmetric to round-off, and the line search holds | MJ, Jeff, Steve |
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

**A failed time step** (December 6, 2026; `tests/test_beam_retries.py`, `docs/notes/retry_state/`). FEBio reads the model back from a dump after a failed time step, and the beam's integration points are not in it: `FEElasticBeamMaterialPoint` has no `Serialize` (at `e4df3f8`, and on develop at `a2a2bdac`). The nodes return to the last converged state; `m_Rt`, `m_Ri`, `m_k` and `m_kn` stay as the failed attempt left them, and the retried time step takes R_p from them. This code does the same by default (`beam_retry="febio"`, `BeamDomain.retry_history`); with `beam_retry="restored"` the points return to the last converged state, which was the only behavior before ([deviations.md](deviations.md), section 0 and row 8l).

| Case | FEBio, and here with the default | Here with `beam_retry="restored"` |
| --- | --- | --- |
| `bm_retry_one_element` (one line2 element, a tip load, `max_refs` 3 with FEBio's time stepper; FEBio 4.13.0 at `e4df3f8` with MKL) | 6 time steps, 6 retries. First retry (t = 0.0454545): first residual 2.783e-1, iterate 1 at 1.299735e-5. Here every state at FEBio's time in FEBio's iterations, displacements to 3e-12 of the largest, the plot variables to single precision. Tip at t = 0.2: uz -0.0969364445699, nodal rotation about y -0.0297 | 8 time steps, 18 retries. First retry: iterate 1 at 2.444968e-3. Tip at t = 0.2: uz -0.0969364445726, nodal rotation 0.6151, as a run in which no time step fails |
| E7's beam alone (six elements, `max_refs` 5; `docs/notes/retry_state/retry_beam.feb`, not a stored case since FEBio does not finish it) | The first attempt ends at a residual of 1.78e-4, the retry starts at 5.53, and all ten retries fail. The same iterates here (4.983834, 5.829864e-1, 2.727328e+1, ...) | The tenth attempt, t = 0.00909, converges and the run goes on |

In these cases, which bend in one plane, the displacements agree under both values: the forces depend on the rotation and the curvature of the points, and the iteration finds the nodal increments that give the right ones; the nodal rotation then carries the difference. Out of plane this is not established: rotations do not commute, elements share nodes, and a trial with one and two elements bent about both axes differed from a run without failures by 2e-5 to 2e-4 under either value, which is also what the element's dependence on the time step size gives there. With contact, E7 (`es_e7_slide_with_retries`, a beam slid over a plate, 27 retries) is FEBio's run in all 30 time steps with the default and parts from it after 16 with `"restored"` ([contact.md](contact.md), "A failed time step"). Whether FEBio intends it is question 36 of [open_questions.md](open_questions.md). Not measured: a failure by a negative Jacobian or inside a line search, and dynamic steps (in FEBio the points' velocities and accelerations are not in the dump either, but `UpdateElement` computes them from the restored nodes before any use, so the stale state with an effect is again `m_Rt`, `m_Ri`, `m_k` and `m_kn`, with `m_Rp` and `m_Ri` in the mass matrix), and a `superelastic beam` through a retry. When every retry of a time step fails, the error names `beam_retry="restored"` (`beam_retry_note`).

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

## 11. A fiber-integrated section (December 2, 2026)

Not FEBio's: a section whose axial force and bending moments come from a uniaxial law integrated over fibers, in FEBio's element unchanged (`elements/fiber_beam_domain.py`, the material `superelastic beam`). It is piece B1 of [nitinol.md](nitinol.md), section 8.1, where what is built, what was measured and what was found are written down: it reduces to `linear-beam` to round-off while no fiber transforms; in pure bending its moment is the law integrated over the fibers; and FEBio's two-node element, whose shear at the Gauss points in bending a linear section does not feel in its moment, needs a fine mesh once the section is superelastic. Gradients wait for BM2.

## 12. A beam that carries gradients (December 2, 2026)

**What this is for** (MJ, December 2, 2026): a beam designed for simulating the expansion of nitinol devices (self-expanding valves, septal occluders), differentiable in the ways that matter for that, in Warp. FEBio's beam is its check in the linear range and not its model: where the two purposes pull apart, this element follows the devices.

Decision BM2, option (b). Built as `elements/invariant_beam_domain.py`, asked for by the domain type `invariant-beam` on a part of two-node elements with FEBio's `linear-beam` material. Not FEBio's element; FEBio's stays as it is beside it.

**Why a second element.** Two things in FEBio's beam stand in the way of what the nitinol devices need ([nitinol.md](nitinol.md), section 8.1). Its state is not a function of the nodal unknowns (section 6), so neither sweep can differentiate it. And its two-node element has a shear strain at its two Gauss points in bending: for a slender beam it is far too stiff on a coarse mesh (measured below), and with a superelastic section the moment itself is wrong until the mesh is fine.

**The element.** Nodes a and b, each with a position and a rotation vector theta, Lambda = exp(theta). With L the reference length and E3 along the element:

    phi      = log(Lambda_a^T Lambda_b)             relative rotation
    Lambda_m = Lambda_a exp(phi / 2)                the section at the middle
    Kappa    = phi / L
    Gamma    = Lambda_m^T (x_b - x_a) / L - E3

One section, at the middle. These are the strains of the geometrically exact beam ([Simo and Vu-Quoc 1986](https://doi.org/10.1016/0045-7825(86)90079-4)) with the rotation interpolated through the relative rotation of the nodes, which is what makes them unchanged by a rigid rotation and independent of the path ([Crisfield and Jelenic 1999](https://doi.org/10.1098/rspa.1999.0352); [Jelenic and Crisfield 1999](https://doi.org/10.1016/s0045-7825(98)00249-7)). The element was written from that idea before the papers were in hand; MJ then supplied both, and it was put beside them (below, "Beside the papers"). The internal force follows from the virtual work L (N . dGamma + M . dKappa) with spatial spins at the nodes, and its rotation rows are then made conjugate to the rotation vectors (BM4 below; the module has the expressions).

```mermaid
flowchart LR
    u["State: positions and<br/>rotation vectors of the nodes"] --> strains["Strains of the section<br/>(Gamma, Kappa)"]
    strains --> section["Section: FEBio's linear one,<br/>or fibers with a law and history"]
    section --> forces["Forces and moments<br/>at the two nodes"]
    forces --> R["Residual"]
    forces -. "section tangent, and 12 reverse<br/>passes for the geometric part" .-> K["Tangent: symmetric, the same matrix<br/>for Newton and the adjoint"]
```

**Choices, and what each costs.**

| Choice | Why | Cost |
| --- | --- | --- |
| The unknown of a node is its total rotation vector, and an iterate adds to it; the rotation rows of the residual are conjugate to it | The state alone gives the element; R(u, p) = 0 defines u; the tangent in those variables is symmetric and serves Newton and the adjoint alike | A node may not turn through a whole turn from the reference (the map from the vector to the rotation loses rank at 2 pi). Changing to the equivalent vector below pi between time steps would lift it; not built. The entries of such a node are taken out of the solver's rule for FEBio's beam rotations, and a node may not belong to both kinds of beam |
| One section per element | No shear in bending, so no locking; half the fibers of FEBio's rule | A two-node element is then a chord of its arc: second order in its length |
| The tangent in two parts, neither derived by hand: G D G^T / L with D the tangent of the section and the columns of G six evaluations of the force kernel with unit resultants (the internal force is linear in the resultants), and the geometric part by twelve reverse passes over the force kernel alone | Exact, and the fibers are evaluated once and never differentiated | Measured on 20 000 elements on a Quadro RTX 8000: 12 ms a linearization with the linear section, 21 ms with 64 fibers a section and 24 ms with 256, against 1.2 ms for FEBio's hand-derived stiffness of its linear beam. With the whole update on a tape, as first built, 64 fibers took 260 ms and 256 took 990 ms. What is left is the twelve passes of the geometric part; a hand-derived one is the next step for speed if it is wanted |
| The same unknowns and inputs as FEBio's beam | Constraints, loads and outputs are FEBio's; every linear case can be put beside FEBio | Shear-deformable: an explicit time step of a thin wire is small. A rod without shear would be faster and could not be compared with FEBio; kept as an option |

**Measured** (`tests/test_invariant_beam.py`, 14 tests, CPU and GPU):

- Objectivity: strains unchanged to 1e-13 by a rigid motion on top of a deformed state, for rotations up to 2.6 rad; none under a rigid motion alone; the element in equilibrium with itself.
- An exact case: a cantilever bent to a half circle by an end moment of pi E I / L. The tip turns by pi and comes back over the clamp to 1e-9 on 4, 8 and 16 elements; its height converges to 2 L / pi with the square of the element length.
- Against FEBio's beam, on a cantilever under two forces and a twisting moment that takes its tip a third of its length away: within 5e-4 of FEBio's three-node element on a fine mesh, from 32 elements. FEBio's two-node element on the same meshes is far too stiff when coarse (on 4 elements its tip moves a ninth of what it should) and comes to this element's answer with the square of the element length.
- The tangent against central differences of the residual, away from equilibrium (1e-8) and at a state of a run.
- The state alone: a converged State gives a zero residual in a system that never ran; 5, 10 and 20 load steps end in the same state.
- The adjoint: `parameter_gradient` at the last state against central differences of runs, for the section's parameters, the three loads and the reference positions (2e-6).

**Beside the papers** (Crisfield and Jelenic 1999, P1; Jelenic and Crisfield 1999, P2; read through a reader's report of both, December 2, 2026).

- **The strains are theirs.** For two nodes their strain-invariant element is exactly phi = log(Lambda_a^T Lambda_b), Lambda(s) = Lambda_a exp(s phi / L), a curvature of phi / L and the strain at the middle with the chord, integrated with one point (P1 section 4b; P2 section 4, which gives reduced integration "to alleviate locking").
- **The nodal moments are not.** They take plain shape functions as test functions, which shares the moment of the section equally between the nodes; here the moments follow from the virtual work of the strains. The two agree to first order in the rotation an element turns through. Theirs is not the gradient of a discrete strain energy; this one is, for a section that has one.
- **The unknowns are not.** They keep rotation matrices at the nodes and update them by spins, which has no limit of a turn; an added-to rotation vector is what they call the total parametrization, and they report its limit of 2 pi as here.
- **Published numbers** (`tests/test_invariant_beam.py`): the curvature of their one-element test to the 15 digits printed, before and after their rigid rotation; their elbow turned a quarter turn under load, where the tip comes down by 10.00000 here as in their invariant element, and the formulations that interpolate rotations give 9.90, 9.47 and 9.44; their 45 degree bend within 0.15 % and the elbow under load within 0.5 %, the differences being those of the nodal moments on a coarse mesh.

**Found on the way, and decided (BM4).** As first built the rotation rows of the residual were moments (conjugate to spins) while the unknowns are rotation vectors, so the tangent was not symmetric even for an elastic section, and FEBio's line search, which follows the work of the residual along the step, stalled on the loaded elbow. The rows are now conjugate to the rotation vectors (a moment m becomes Jl(theta)^T m, Jl the map from a change of the vector to a spin). The internal force is then the derivative of the work of the section with respect to the unknowns: the tangent is symmetric to round-off away from equilibrium too, the line search works where it stalled, and a symmetric solver serves. Taken on MJ's word to do what makes the best beam for the purpose. The price: a load on a rotation component of such a node is the force conjugate to the rotation vector, which is a moment only while the node turns about the axis of the load (any planar problem) or little. Device models load by forces, contact and prescribed motion, which this does not touch; a true applied moment would need converting in the load, which is not built.

**With a superelastic section** (piece B3 of the nitinol note; `tests/test_invariant_beam_fibers.py`, 9 tests, CPU and GPU): fibers that follow the uniaxial law, as one launch over elements and fibers that a tape follows, with their positions and areas computed from A, I1 and I2 so that those carry gradients, and the fiber states as history held by each State. In pure bending on 4 elements the moment at every state is the law integrated over the same fibers (1e-8), where FEBio's two-node element needs many more. The reverse sweep through a cantilever pulled until its outer fibers transform and then partly released agrees with central differences of runs to 2e-5 for the nine constants of the law, the section (G, A, I1, I2) and the loads. The forward sweep refuses such a section: with hundreds of fibers one is always near a corner of the law, where its two-sided differences are wrong.

**Dynamic steps** (built December 2, 2026). The consistent mass of the translations, as FEBio's beam, and one rotary inertia at each node, rho (2/3)(I1 + I2) L / 2, acting on the second time derivative of the rotation vector: the rotary inertia of the section for small rotations with its axes made alike, with no gyroscopic term. For the wire of a device it is small beside the translational inertia, and what it buys is that the element needs nothing of its own in a dynamic step: the system applies its mass and damping as it does a solid's, and the sweep over a dynamic run differentiates it as any other part. Measured: the tip of a cantilever that swings out to a sixth of its length over twenty units of time is within 2e-3 of FEBio's three-node beam (which has the rate of angular momentum of its sections) on 32 elements; `run_gradient` through 12 dynamic time steps agrees with differences of runs for the section and a load (2e-5), and through 30 time steps with a superelastic section whose fibers transform while the wire swings (1e-4). Not built: alpha_f below 1; the real rotary term (P2, section 2.2), for a thick strut spun fast.

**Contact with a surface** (built December 2, 2026; MJ: start from the contact potential, as the TPVR work has used). FEBio's wire-against-surface interface, the edge-to-surface contact potential, was already here in FEBio's form (`contact/edge_to_surface.py`). It now has the smooth form that the contact potential between surfaces has ([contact_in_run.md](contact_in_run.md)), as the constraint type `smooth edge-to-surface contact potential` or with `contact="smooth"` of a run: the same law, search and exact tangent, with Gauss points along the edge, points on the facets by facet size, and a `radius` of the wire, so that R_in and R_out are distances from the wire's surface. The force acts on the centerline: no moment and no friction. Measured (`tests/test_beam_contact.py`, 7 tests, CPU and GPU): a cantilever wire pressed onto a fixed plate rests with its surface between zero and R_out above it; a thicker wire rests higher by the difference of the radii; the tangent with contact against differences (1e-6); `parameter_gradient` against differences of runs for kc, the section and the load (2e-5); and the reverse sweep with a superelastic section whose fibers transform while the wire lies on the plate (1e-4). Two things seen: FEBio's own form puts its facet points at the facet nodes, so on a plate of facets large beside R_out the wire goes down between them (it wants facets of the size of R_out); and a wire of no radius resting within R_in of a lattice of points is ill-conditioned, so a thin wire is given its radius in R_in, as an input for FEBio would, or a `radius`. 

**Sliding contact, by penalty** (built December 2, 2026; MJ: sliding-elastic also makes sense, if it works). FEBio's `sliding-elastic` is between two surfaces of facets, which a beam does not have (between two deformable surfaces it is in `contact/sliding_pair.py`, on `main` since December 3, with friction). So this is its counterpart for an edge, the constraint type `edge-to-surface sliding` (`contact/edge_sliding.py`): points along the edge are projected onto the closest facet of the surface, found through a `wp.Mesh` of its triangles refitted at every update, and a penalty acts on the gap between the wire's surface and the facet, in compression only and without friction. The surface may deform: its nodes get the opposite forces. The force is the gradient of the penalty energy in the five nodes of a pair and the tangent its second derivative, by fifteen reverse passes through the pair kernel; it is symmetric. The penalty and the radius of the wire are parameters with gradients. Measured (`tests/test_beam_contact.py`, class `Sliding`, 6 tests, CPU and GPU): the closest point of a triangle against a search, in its face, edge and corner cases; the wire resting on a plate of facets 2 across, 0.01 into it at a penalty of 50; the tangent against differences of the residual (1e-6) and symmetric (1e-10); `parameter_gradient` against differences of runs for the penalty, the radius, the section and the load (1e-4); a plate held only at its bottom that gives way under the wire; and the reverse sweep with a superelastic section (2e-4).

| | Contact potential (smooth form) | Sliding by penalty |
| --- | --- | --- |
| The gap | Between points of the wire and points on the facets, within R_out | Between a point of the wire and the facet itself |
| The surface mesh | Needs points at a spacing of about R_out: fine facets, or points by facet size | Any size of facet |
| Smoothness | The energy is smooth; pairs enter and leave at zero force and stiffness | The stiffness jumps where a point touches |
| Penetration | None: the force grows without bound toward the surface, and acts from R_out away | Of the order of the pressure over the penalty |
| Settings | kc, p, R_in, R_out | A penalty |
| Used so far | The TPVR work | New here |

Not built for it: friction, an augmented Lagrangian, a penalty on a load curve.

**The choice of a run** (December 6, 2026). `build_system(model, beams="invariant")`, `--beams invariant` on the command line, runs every line2 part with a beam material as this element without an edit of the input; `--preset febio_warp` asks for it, `--preset febio` and the default keep FEBio's element. The coverage report and the run's banner say the model is not FEBio's; a line3 part keeps FEBio's element (`analysis/choices.py`; `tests/test_invariant_beam.py`, `Binding`).

**Robustness (December 6-7, 2026).** On the project 152 baseline remeshed for this element (line2 at 0.5 mm), a run with `--beams invariant` stopped in step 2 at t = 1.557: Newton stalled at every cut of the time step down to 5.6e-4, the line search taking about 0.12 of each step. The cause is not in the element:

- *What was ruled out.* The rotations at the stalled iterates are small (|theta| at most 1.04 rad, the relative rotation of an element at most 0.1 rad), so neither the whole turn of the total rotation vector nor the branch of log(Lambda_a^T Lambda_b) is near. The beam's blocks agree with differences of its own residual to 2e-10, along random directions and rotations alone, and du . K_beam du > 0 along the step. The material tangent alone and a cap on the increment stall the same way.
- *The cause: FEBio's contact form at a valley.* A wire node rested on the edge between two facets of the vessel that meet at 14.5 degrees, a valley seen from the lumen. FEBio's `edge-to-surface sliding contact` keeps a node on one facet and pushes it along that facet's normal. As the node changes facet the force turns by the angle between the normals: by 20.9 of 81.8 on that node, its component across the edge from -10.3 to +10.5. The residual jumps there and has no root, so the work along the Newton step changes sign at the jump and the line search stops at it. The wire is nearly massless (inertial stiffness 4.5 a node at dt = 5.6e-4 against 488 of penalty), so a shorter time step leaves the node in the same valley. FEBio's beam meets the same fault: the run with it on the line3 mesh failed a time step at t = 1.53 the same way and got through after one cut. Which node rests on which edge at which time decides whether a run recovers. The accepted states before the stall were not roots either: the input's dtol and etol of 0.01 accepted t = 1.5457 with the beam's rotation rows alone carrying |R| = 16. An adjoint at such a state is off by a facet jump, however exact its tangent.
- *The fix for the contact: `edge_contact="closest"`.* Each `edge-to-surface sliding contact` of the input runs as this code's `edge-to-surface sliding` (`contact/edge_sliding.py`, `EdgeSliding.from_febio_form`). Its force is the gradient of a penalty on the distance to the closest point of the surface. Across a valley between two facets, seen from the wire, that direction turns continuously, so a node resting in a valley has a root; its tangent is the exact second derivative. At a ridge seen from the wire, the closest point of a penetrating point jumps between the two facets at the bisector, and the direction jumps as FEBio's does (a stenosis, a saddle or the diagonal of a warped quad4 make ridges; a lumen is mostly concave). From the kept state at t = 1.5457, the stalled time step converges in 8 iterations, quadratically at the end (R^2 from 1.4 to 1.2e-8), and the run went on 60 time steps to t = 2.14 with no failed step. The interface keeps the record's name, edge list, surface, penalty with its load curve and the step in which it is declared. Its radius is 0 and its reach is the longest edge of the surface's facets. It differs from FEBio's in four more ways: Gauss points of the segments in place of the nodes; a quad4 facet as two triangles; a point further behind the surface than the reach carries nothing; and an open rim is rounded (below, the crimp), where FEBio's form leaves a node past it free. `search_tol`, `seg_up` and `search_radius` of the record are not read. Friction on it is not built and is refused.
- *A second fault, in the line search: `line_search="bracket"`.* The small reproducer, built from case E3 with its plate folded into a valley along the wire, showed a second fault. Started 0.1 up the slope, the wire stalled with the continuous contact too, at the first time step. The tangent is right to 1e-10, but the first increment slides the wire across the valley into the far side, which the tangent does not see yet. The work at the full step is then 78 times that at its start and of the opposite sign. FEBio's search accepts the first step whose work is within `lstol` (0.9) of that at the start, which here is about a tenth, at every iteration. The residual falls by a tenth an iteration, and 25 reformations were not enough (with the rim rounded, below, it gets through in 19). FEBio's two-node element passed only because its stiffer first increment stopped short of the valley. `line_search="bracket"` (`solvers/nonlinear/newton.py`, `bracket_line_search`) brackets the root of the work between the two signs when the full step overshoots, and follows FEBio's rule otherwise (the full step is accepted on `lstol`; a step below `lsmin` is not counted as converged; `lstol` 0 switches it off). It changes the length of the step only, so the residual, the tangent, the converged states and the adjoint are those of the model.
- *Measured* (`tests/test_edge_contact_choice.py`, CPU): with FEBio's form the valley stalls (at t = 0.3); with the closest point it runs to the end; started 0.1 up the slope, with the bracket as well, it converges in 9, 3, 3, 4, 3, 3, 3, 5, 3, 3 iterations a time step (FEBio's search: 19 in the first, since the rim was rounded; before, no convergence). FEBio's beam with both takes 5, 6, 2, 2, 2, 2, 2, 3, 2, 2. The gradient by the adjoint with respect to the penalty, the section and the load agrees with central differences of runs to 1e-4 through that run, where both act.
- *The preset of this code* (MJ, December 7, 2026) has all three: `edge_contact="closest"` with the rounded rim, the bracket (`line_search="edge-contact"`: the bracket where the model has an edge-to-surface sliding contact, FEBio's search elsewhere, since in the mini clip's release the bracket made the path depend on rounding; `"bracket"` asks for it in any model) and, with `beams="invariant"`, the cap on the rotation of an iterate. FEBio's form and FEBio's line search stay the defaults and the values of `--preset febio`, so the published inputs run as FEBio's are unchanged. Beside it, a separate run ran the smooth edge-to-surface contact potential against the vessel in place of FEBio's sliding form (FEBio's beam, steps 2 and 3 from one t = 1 State): 616 iterations against 934 with no failed attempt, the same wall time (its pattern changes every time step), and a vessel that moves 0.03 mm on average and 0.33 at most from the sliding run's (the potential holds the wire's surface at a standoff; sliding contact acts on the centreline). The closest-point form keeps the sliding penalty's model on the centreline (radius 0) and FEBio's penalty.
- *The crimp by contact: the open rim of the closest point.* With both choices the full baselines still failed in step 1 (the crimp by the two tubes), at t = 0.74 (0.5 mm) and 0.79 (0.25 mm), with residuals growing to 1e77; with a fallback to the material tangent, a converged state left a node's total rotation vector at 6.77 rad, near a whole turn. The cause was again the contact, not the element: the rule for a point past an open rim of the surface. Its gap was the distance to the rim edge, signed by the side of the rim facet's plane, so it jumped by twice that distance where a point crossed the plane. The tubes end at the frame's waist; as they closed, 174 frame points 2 to 2.9 mm beside a tube's rim crossed the plane of its last facets and were held behind a tube they never touched (point forces up to 17 105, where pressing points carry 100 to 250). The input's dtol and etol of 0.01, against norms that the prescribed tube nodes dominate, accepted that state with |R| = 4.5e5; the near whole turn came from it. With such points left free, the largest |theta| through the crimp is 1.20 rad. The rim is now rounded: past an open rim the gap is to the plane of the rim facet, h - rho, and the energy is eps w psi <-g>^2 / 2 with psi = (1 - s^2)^2, s the distance beside the rim over `rim_width` (by default a quarter of the mean length of the open edges: 0.91 mm on the tubes, 0.36 mm on the vessel), and nothing beyond (`contact/edge_sliding.py`, the module docstring). The force is continuous across the rim edge and across the plane, it is written out with the turn of the facet's normal, and the tangent is the second derivative by reverse mode as before; past a node of the rim between two facets at an angle the plane is that of the facet found, and the gap can jump there by the depth times (1 - cos angle), second order in the angle. `tests/test_edge_sliding_rim.py` holds it: a wire 0.6 beside a plate's rim, lowered through the plate's plane, feels nothing (before: 375) and runs as a free cantilever (before: no convergence at t = 0.9); 0.2 beside it, on the rounded part, the force against differences of the energy, the tangent against differences of the residual, and the gradient by the adjoint against differences of runs (penalty, load, E and I1) to 1e-4. The valley reproducer started 0.1 up the slope now ends with FEBio's line search too, in 19 iterations at its first time step with steps of about 0.09; the bracket takes 9.
- *The element at a far iterate: a cap on the rotation of an iterate.* What is left in step 1 is the element's own fault: at a first iterate far from equilibrium the geometric part of the exact tangent, at resultants not in balance, is indefinite, and the solve returns its near-null mode amplified, an increment that turns a node by 1.2 to 17 rad and does not descend (du . R < 0). Newton now scales an increment that turns a node of the invariant beam by more than `ROTATION_CAP` (1 rad) as a whole to it, before the line search (`solvers/nonlinear/newton.py`; `rotation_cap` of the domain). It changes the path only: the residual, the tangent, the converged states and the adjoint are those of the model. 0.5 rad stalled a load step of a test that asks for more (the 45-degree bend in three steps); 1 rad leaves every beam test as it was. `tests/test_invariant_beam.py` (RotationCap): the half circle in two steps, capped, ends at the half circle to 1e-9, and the gradient through a capped run agrees with differences of runs to 1e-5. A fallback to the material tangent when du . R <= 0 did as well on the crimp and is not built. A capped iterate is never taken as converged (its norms are those of the scaled increment), and a quasi-Newton update is given the direction as solved with the step times the scaling.
- *Measured on the remeshed baseline*, `--preset febio_warp` (our beam, the closest-point form with the rounded rim, the bracket, the cap of 1 rad), all three steps to t = 3: at 0.5 mm, 213 time steps and 794 iterations with no failed time step (the cap fired 5 times, on increments of 1.18 to 6.51 rad); at 0.25 mm, 214 time steps and 759 iterations, one failed time step (t = 1.51, a negative Jacobian in a part of the vessel) and no cap. The frame crimped by prescribed displacement in place of the tubes runs to the end too. The accepted states of these inputs are roots only to their tolerances (dtol and etol 0.01 against norms that prescribed nodes dominate): an adjoint at a state with a residual of a few percent of its forces is not the gradient of the run, so a gradient run needs a tighter dtol or a residual test.
- *Repeated* (December 7, 2026): the 0.5 mm baseline under `--preset febio_warp` three times, twice on one Tesla P100 and once on another, with the same code: the same 213 time steps and 794 iterations at the same times, and final positions of every node, the frame's among them, within 2.8e-11 mm (2.6e-12 of the largest displacement); the sums of |u| over the two vessel sets within 1.1e-11. The path is that of round-off: the line search, the cap and the contact pairing take the same course in each run.
- *A failed run* (December 7, 2026): on the project 152 input with a patch (`pericardial_patch_location_1_stiffness_1.feb`, the frame remeshed at 0.5 mm), `--preset febio_warp`, `dtol` and `etol` 1e-4 in every step and the time steppers removed (so no time step is retried), with the patch's E 1 % lower. Run twice on Tesla P100s with the same code: the first ran to t = 3; the second stopped at t = 2.4, no convergence in 50 reformations. Its residual cycled with period three between 2.7e-4 and 2.0e-3, with the line search taking the full step at every iteration. Pressing at that time (in the unmoved run): the frame on the vessel, `stent_proximal` (about 660 pairs), and on the bottom tube, `Stent_bottom_tube` (about 120 pairs), both edge-to-surface sliding contacts in the closest-point form. The two runs part at t = 0.9, at the end of the crimp, where the cap acts (14 times in each run, at t = 0.2 and 0.9). This was a single failure; it has not been looked into further.

**Not built.** More than one turn of a node (MJ, December 2: probably not needed; to be looked at only if a device asks for it). A converged time step that leaves a node within 0.1 rad of a whole turn is refused with the reason (`WHOLE_TURN`). A curved reference. Three-node elements. A hand-derived geometric stiffness. Crossings in a braid are not planned (MJ, December 2).

**Mass damping on a beam part (December 6, 2026).** FEBio 4.13.0 cannot run it: its beam's body force gives `FEMassDamping::force` a point without an `FEElasticMaterialPoint`, and the run stops with a segmentation fault, whatever C ([open_questions.md](open_questions.md), question 38). What that body force integrates, H_i C v rho A, is C times the translational consistent mass times v, and that is what runs here: the load acts through the part's mass blocks, which for `linear-beam` are the translational ones (`mass_coefficients`). On the `invariant-beam` the mass blocks also hold the rotary inertia, so the damping acts on the rotations as well. The coverage row names the FEBio fault. The beam inputs of the TPVR study have no damping and rely on `rhoi` 0.

**Load curves on the section (December 6, 2026).** FEBio sets a parameter with a load curve (`<E lc="2">10</E>`) to the value of the input times the curve at the time being solved, before every time step (`FESolver::InitStep`, `FEModel::EvaluateLoadParameters`), and `FEElasticBeamMaterial` reads it in every evaluation after that; the section is total (N = E A Gamma), so a step in E acts on the whole strain at once. Both beams read the section through `beam_domain.SectionCurves`: the values of the input stay the parameter array, and the array in use is that array times the curve values, formed by a kernel in `update`, so a gradient reaches the values of the input. A curve on the density is refused, and on A, I1 or I2 in a dynamic analysis, where FEBio's mass follows them and ours is a constant of the system. Against FEBio 4.13.0 (e4df3f8, MKL) on `bm_cantilever_curves` (every constant on a curve, static) and `_dynamic` (E, G, A1, A2): 3e-12 and 2e-12 of the largest displacement, in FEBio's 41 and 44 iterations; for our beam, a constant curve value against the scaled value, and the gradient with respect to the section through a stepping E against differences of runs (`tests/test_beam_curves.py`).

**The simple nitinol level on a beam (December 6, 2026).** `nitinol.effective_modulus_nitinol_beam(system, part, release_time, release_factor)` is the pairing `effective_modulus_nitinol` gives a solid: after the release time E and G of the part's section are multiplied by the factor (v held, as for the solid, so G follows E). FEBio's form of it is a STEP load curve with the points (release_time, 1) and (a later time, factor) on E and on G, and the two agree at every state on both beams to 1e-12. On the `invariant-beam` the factor is a parameter with a gradient, `<part>.release_factor`, checked against central differences of runs to 1e-6. A section of fibers with a law, which does not read E, is refused.

**A round wire as one number (December 6, 2026).** `nitinol.round_wire(system, part, radius)` gives the section A = A1 = A2 = pi r^2 (shear areas equal to A, as the baseline TPVR frame has them; r = 0.1875 gives its numbers) and I1 = I2 = pi r^4 / 4, formed from the radius in the kernel of the section in use, so that on the `invariant-beam` the radius `<part>.wire_radius` carries a gradient through all five. The same as the five numbers in the input to 1e-12 on both beams; the gradient against central differences of runs to 1e-6. Static analyses only (the mass reads A, I1, I2 and its dependence on the radius carries no gradient); rectangular struts later.

**Both on the ring in the tube.** The elastic ring of `tests/test_ring_in_tube.py` with a release at t = 2.05 (factor 0.75) and its section as a round wire of radius 0.25: the release opens the vessel less, and the gradient of the deployed mean radius with respect to the wire's E, the release factor and the wire radius, by the adjoint of the last state, agrees with central differences of runs to 1e-5 relative (`ReleasedRing`, comprehensive tier).

## 13. Toward a beam-based TPVR expansion (December 2, 2026)

MJ: do the ring; think about the ideal contact for thin wires, which in practice are often covered by cloth that does not let them move through tissue as easily; start to think about friction; then explore step by step toward a beam-based TPVR expansion like the tet-meshed models of the FEBio model repository, with a simple vessel first and HGO later. Keep it simple and incremental; not the full TPVR yet.

### 13.1 The ring in a vessel: built

`tests/test_ring_in_tube.py` (5 tests). A zigzag ring of 6 crowns (48 beam elements of wire of radius 0.25 on a radius of 11) is crimped by radial forces, the contact with the vessel is brought on (its penalty on a load curve, since the ring starts where the wall is), and the forces are released so that it opens into a neo-Hookean vessel of radius 10 with held ends. Contact is the penalty contact of section 12.

- **Elastic ring, soft vessel (E = 1):** crimped to a radius of 8.7, clear of the lumen; deployed at 10.86, having widened the vessel. The gradient of the deployed mean radius by the adjoint of the last state agrees with differences of runs to 1e-5 (measured: 11 digits) for the vessel's stiffness, the penalty and the wire's section.
- **Superelastic ring, stiffer vessel (E = 30):** its fibers transform fully in the crimp (radius 4.5) and are still 42 % transformed when deployed at 9.77: it sits on the unloading plateau, as a nitinol frame does. The reverse sweep through the 66 states, with the fiber history and the contact, agrees with differences of runs to 1e-5 (measured: 1e-8) for the vessel's stiffness, the reverse start stress of the law (the force the ring pushes back with), the modulus and the wire's radius. On a CPU the run takes 7 s and the sweep 1.7 s.
- **Found:** crimping by forces is fragile with a superelastic ring (a force on a plateau): of three force levels tried, one did not converge during the release. A crimping tool that is moved, as the TPVR inputs have, is the next step, and is displacement control.

This is use (a) of the nitinol note in its smallest form: the deployed shape of a frame, differentiated with respect to the vessel's properties.

### 13.2 What contact a thin wire needs

| Question | What a thin wire asks | Where the two forms that are built stand |
| --- | --- | --- |
| What does the tissue touch? | A bare wire: a line of small radius, with a pressure that is high and local. A covered frame: the cloth, which spreads the wire's force over an area and bridges the cells between struts | Both treat the wire as a line with a radius. Neither has a cover |
| The surface mesh against the wire's size | The wire (0.1 to 0.3 mm) is far smaller than a vessel element (0.5 to 2 mm) | Penalty: the gap is to the facet, any size. Potential: needs points on the facets at about R_out, and R_out of the order of the wire's radius means many points |
| Can the wire pass through? | It must not, at any step size | Potential: no penetration, and a step limit of R_out. Penalty: penetration of pressure over penalty; a wire that jumps past the surface in one iterate is pushed back from the far side only while within `search_radius`, so the step must be limited too |
| Sliding along the vessel | Bare metal on tissue slides easily; cloth on tissue much less | Both are frictionless |
| Gradients | Exact at the pairs held | Both; the potential is smooth as well, the penalty has a corner where a point touches |

**What looks ideal, in the order to try it.**

1. **The wire as a line with an effective radius**, by the penalty contact, with the radius that of the wire plus the cover's thickness where there is one. Built. It is the simplest thing that is right for a bare wire, and for a covered one it gets the standoff right and the spreading of the force wrong.
2. **A cover as a surface.** The cloth as membrane or shell elements over the cells of the frame, tied to the wire's nodes, in contact with the vessel through the contact between surfaces that exists (the smooth contact potential). This is what the cloth is, mechanically: it carries the contact, spreads it, and seals. It needs shells tied to beam nodes (nodes shared between a beam part and a shell part, which the field table allows) and a cloth material (a membrane with almost no bending stiffness). The wire's own contact then matters only where the cover is absent.
3. **Friction**, below.

### 13.3 Friction: a first design; the wire's friction built December 6, 2026

**As built (December 6, 2026).** Friction of the wire on the edge contact, as `fric_coeff` on FEBio's `edge-to-surface sliding contact` (FEBio-Warp only: FEBio's class has none; [deviations.md](deviations.md), row 14m; `contact/edge_friction.py`). The law is the one below with the normal part left FEBio's: the tangential part of the vector to an anchor, capped at mu t_n, the anchor a material point of the surface committed per time step (moved by the return mapping after a slip, so a steady slide keeps mu t_n). The tangent is the differences of the law per node plus the change of the weights; gradients are refused, so the held-branch history adjoint described below is still to build. Checked in closed form and against differences of the residual (`tests/test_edge_friction.py`), not against FEBio.


Why it matters here: a covered frame does not slide in the vessel as a bare one does, so where it lands depends on the path of the release (it is deployed progressively from a sheath), and its resistance to migration is friction. Without friction the deployed position along the vessel is set by geometry alone.

- **The law.** Coulomb, regularized: at each contact point a tangential traction t_T = eps_T (slip since the point stuck), capped at mu times the normal traction, with the slip measured on the surface the point is in contact with. This is what FEBio's sliding-elastic has (its `fric_coeff`), and what the penalty contact here would get.
- **It is history.** The stick point of each contact point is a state that the step updates and commits, exactly as a fiber's martensite fraction is: committed and trial arrays per point of the edge, held by each State. The mechanism of [materials.md](materials.md) and section 12 carries it, and the reverse sweep differentiates it like any other history, with the stick or slip branch of each point held as the forward run found it.
- **What it costs.** The tangent is no longer symmetric in slip. The stick-slip switch is one more corner (5.5 of the nitinol note), next to the contact's own; a smoothed friction law (a tangential traction that saturates smoothly) is the form for optimisation. The slip is measured on a facet, so a point that moves from one facet to the next has to carry its stick point with it.
- **The order.** After the cover as a surface is decided, since friction between cloth and tissue is between two surfaces. For that route the friction exists: FEBio's `sliding-elastic` between two deformable bodies, with stick and slip, came to `main` on December 3 (`contact/sliding_pair.py`), after this section was first written; its gradients are to be checked before it is relied on in a sweep. Friction of the wire itself, on the edge contact of section 12, is what the design above is for.

### 13.4 Steps toward a beam-based TPVR expansion

Each a small piece with its tests; T1 and T2 are built.

| # | Piece | Needs |
| --- | --- | --- |
| T1 | The ring in a vessel, with gradients | Built (13.1) |
| T2 | A crimping tool that is moved, in place of crimping forces | Built as an analytic cylinder, not a meshed tool: the constraint `rigid cylinder` (`constraints/rigid_cylinder.py`, FEBio-Warp only), whose radius follows a load curve, with an extent along its axis for a sheath drawn back (13.6) |
| T3 | A frame of several rings joined by connectors, and its generator (crowns, rows, strut length, wire radius as arguments), so that frame geometry is a set of numbers | Beam nodes shared by more than two elements, which the element allows; the reference positions as parameters carry gradients already |
| T4 | A vessel that is not a straight tube: a curved and tapered one, generated | Nothing new |
| T5 | The vessel material: neo-Hookean, then HGO with fibers, then prestretch | All on `main` for solids; the prestrain constraints for a vessel that is in equilibrium as imaged |
| T6 | A dynamic release with mass damping, as the open TPVR inputs are run | The beam's dynamics (built); a dynamic step followed by a static one is on `main` |
| T7 | The cover, and then friction | 13.2 and 13.3 |
| T8 | A comparison with one of the open tet-meshed TPVR inputs: the same frame as beams and as tets, in the same vessel | The effective-modulus frame of the open inputs as the tet reference; a statement of what is expected to differ (a beam has no section deformation) |

T2 and T3 come first: they make the crimp robust and the frame real. The inverse problem of the nitinol note (the vessel's properties from the deployed shape) can be tried on T1 already.

### 13.5 The inverse problem on the ring: what a deployed shape determines (December 3, 2026)

The question of the nitinol note, on the model of 13.1 as it is: run the ring in a vessel, take the deployed positions of its 48 nodes as the measurement, and recover the vessel's modulus with `levenberg_marquardt` (`sensitivity/fit.py`). Nothing was added for it. Runs on a Quadro RTX 8000; scripts not kept, the numbers are from them. Unverified against anything but the model itself: the target is the model's own result.

**The modulus is recovered.** Elastic ring, vessel modulus 1, Jacobian from the forward columns at the last state (`displacement_jacobian`): from starts of 0.2, 5 and 30 the fit returns 1 to 1e-11 in 14, 6 and 12 runs.

**A ring measures one number.** Every parameter moves the deployed ring in the same way, a change of its radius: the columns of the Jacobian for the vessel's modulus, its Poisson ratio, the contact penalty, the wire radius of the contact, and the wire's modulus and second moment are parallel to within 0.2% (cosines of 0.998 to 1.000 in size; the wire's against the vessel's with the sign reversed). So:

| Asked of the ring's shape | Result |
|---|---|
| Vessel modulus alone, the rest known | Determined. Standard deviation of log E per unit of position noise per coordinate: 3.1 (E = 0.3), 1.1 (1), 0.53 (3), 0.44 (10), 0.70 (30). With noise of 0.1 on a ring of radius 11, 5% at E = 3; six fits with noise gave 4.4% |
| Vessel modulus and the wire's modulus | Not separable (the factor is 53 in place of 0.53): only the ratio of the two stiffnesses is in the shape. The device has to be known; it is the force gauge |
| Vessel modulus and Poisson ratio | Not separable (235) |
| Vessel modulus and wall thickness | Trade against each other: wall 2 with E 1.5 and wall 0.5 with E 6 give the radius of wall 1 with E 3 to 0.045 and 0.013 (a change of E by a factor 2 moves it by 0.27). It is close to the product E t that is measured |
| With the lumen's nodes measured as well | Modulus alone 0.34; with the Poisson ratio 1.1; with the wire's modulus 7.3. The shape of the wall around the ring separates what the ring alone cannot, at a cost of a factor 3 to 20 in noise |

**Where it is sensitive.** The radius answers to the modulus where the ring and the vessel are of comparable stiffness (d(radius)/d(log E) of -0.04, -0.13, -0.27, -0.32, -0.20 for E = 0.3 to 30). A vessel much softer than the ring leaves it open at its own radius, a much stiffer one holds it at the lumen's, and in both the shape says little.

**The superelastic ring.** The ring of 13.1 with the superelastic section, crimped by forces (level 0.8, 60 steps), in vessels of four moduli. Measured on the same GPU, December 3, 2026:

| Vessel modulus | Deployed radius | Largest martensite fraction, deployed | d(radius)/d(log E), reverse sweep |
|---|---|---|---|
| 1 | 10.857 | 0 | -0.129 |
| 3 | 10.379 | 0.19 | -0.600 |
| 10 | 9.913 | 0.37 | -0.216 |
| 30 | 9.767 | 0.42 | -0.075 |

On the unloading plateau the ring pushes back with a nearly constant force, a softer spring than the elastic ring, so at E = 3 the radius is about twice as sensitive to the vessel as the elastic ring's best (-0.60 against -0.32). At the same point the radius is also sensitive to the law (d(radius)/d(log p): `s_MA_f` 0.45, `r_stress` 0.30, `s_MA_s` 0.09): the law has to be known, as the wire's modulus had to be for the elastic ring.

**The superelastic fit.** The measurement is the mean radius alone and the Jacobian is 1 x 1, from the reverse sweep through the history (`run_gradient`), because the forward sweep refuses the run (below). Vessel modulus 3, bounds 0.5 to 100 on the modulus: from starts of 1.5, 10 and 30 the fit returns 3 to 1e-12 in 7, 16 and 16 runs (47 s, 99 s and 93 s). The misfit falls by orders of magnitude per step near the solution, as with an exact Jacobian.

**A known problem, not investigated.** `run_sensitivity` refuses the superelastic ring at its first state (time 0.05) for the direction of the vessel's modulus, where the vessel is not yet loaded. It looks like a false positive of `_require_smooth` in `sensitivity/forward.py`: a difference of the residual that is zero but for round-off, read as a corner. The reverse sweep is not affected.

**Tests.** `tests/test_ring_inverse.py`: the elastic fit from a start of 5 and the parallel columns (quick tier), the superelastic fit from 1.5 (full tier). The target is the model's own result: these hold the fit and its Jacobian, not the mechanics, and nothing here is verified against FEBio.

### 13.6 The crimping tool as an analytic cylinder: built and measured (December 3, 2026)

T2 of 13.4, built as a formula rather than a meshed tool: the constraint `rigid cylinder` (`constraints/rigid_cylinder.py`; [deviations.md](deviations.md), row 14k; [beyond_febio.md](beyond_febio.md), A23). The nodes of a set are held inside a cylinder about an axis by a penalty on the gap between the wire's surface (`offset`, the wire's radius) and the cylinder; the radius follows a load curve, so the crimp is prescribed as a displacement of the tool. An extent along the axis with a smooth `ramp` is there for a sheath drawn back, not yet used in a run. FEBio-Warp only, and unverified against FEBio: FEBio would crimp with a meshed tool and a contact interface, and its nearest constraint is the rigid wall (a plane). In `tests/test_ring_in_tube.py` the option `crimp_to` replaces the crimping forces by this cylinder (radius 11.25 at time 0, `crimp_to` at times 1 and 2, 12.5 at time 3; penalty 2000).

**What is held** (`tests/test_rigid_cylinder.py`). The force and the blocks against the formulas written out, inside and outside, with an offset, a tilted axis and an extent with ramps; the blocks are symmetric and the derivative of the force; the radius and an end follow their curves. The elastic ring alone is crimped to 4 and returns to its shape to 1e-6; its crimped radius has the adjoint gradient of the differences of runs for the cylinder's radius, penalty and offset. The superelastic ring crimped to 6 has the reverse sweep through its history, with the cylinder, against differences (4e-11 to 1e-8).

**Radial force against the cylinder's radius**, the superelastic ring alone crimped to 4 (sum of the radial forces of the 12 crowns that press, on a Quadro RTX 8000):

| Cylinder radius | Loading (closing) | Unloading (opening) | Largest martensite fraction, unloading |
|---|---|---|---|
| 10.5 | 26.5 | 12.2 | 0.25 |
| 10.0 | 27.6 | 12.4 | 0.44 |
| 9.0 | 27.1 | 12.7 | 0.78 |
| 8.0 | 26.4 | 13.2 | 1.0 |
| 7.0 | 27.1 | 17.6 | 1.0 |
| 6.0 | 31.8 | 25.2 | 1.0 |
| 5.0 | 38.9 | 34.4 | 1.0 |
| 4.0 | 46.7 (held from time 1 to 2) | 46.7 | 1.0 |

The two plateaus show: about 26 to 28 while the fibers transform on loading (radius 10.5 to 7.6), about 12.1 to 12.9 while they transform back (8.5 to 10.5; values read off the steps, interpolated to the radii of the table), and the martensite's elastic line between. The ring leaves the cylinder at 11.0 and returns to radius 11.000 with no martensite left. The elastic ring of the same section, crimped to 4, rises from 75 to 169 with no plateau.

**Into the vessel.** Crimped to 4 into the vessel of modulus 3 and released, the superelastic ring deploys to 10.3781 (crimped by forces at level 0.8: 10.3794); crimped to 3 into the vessel of modulus 30, to 9.7660 (by forces: 9.767). Both converge.

**What is not robust yet.** The release from a full crimp takes small steps: about 800 time steps for the 60 asked, with the steps cut to about 5e-4 of the time while the ring unloads from martensite (17 min and 13 min for the two vessel runs on the GPU). The ring alone crimped to 3 does not converge in its release, with a penalty of 2000 or 200, and with 60 or 120 steps: with 60, one step at time 2.81 lands on another equilibrium (all 48 nodes pressing, force 1900, the fibers transformed again) and Newton fails later at 2.96; with 120 it fails at 2.07. The cylinder's force and tangent are held by the tests above, so this is the solution path of the superelastic beam under a held displacement, not yet investigated. The full-tier test therefore holds the vessel run by its convergence and deployed radius, and the gradient there by its sign only.

**About a centreline (DRAFT, December 14, 2026; unverified against FEBio).** A setting `centreline` (a polyline, `<pt>x,y,z</pt>` each, in place of `axis`) makes the cylinder a tube about a curve: a crimping tool that is curved from the start along the centreline of a curved vessel and closes on it. The literature crimps in curved vessels by a tube about the centreline (Perrin et al., *Int J Numer Method Biomed Eng* 2015;31:e02698, [doi:10.1002/cnm.2698](https://doi.org/10.1002/cnm.2698): a sheath whose diameter is reduced and whose axis is curved along the centreline) and crimps generally by a rigid cylindrical surface moved radially with contact (Bressloff, *Cardiovasc Eng Technol* 2022;13:735, [doi:10.1007/s13239-022-00614-6](https://doi.org/10.1007/s13239-022-00614-6)); here the tube is a formula, with no mesh to fold where the radius exceeds the radius of curvature.

- The polyline is extended at each end by 100 along its end segment. For a node at x, c is the closest point on the segments (the first segment in order on a tie), r = |x - c|, n = (x - c) / r; a is the segment's unit direction if c is inside it and **a = 0 if c is a vertex** (outer side of a bend, or past an end: the node sees a sphere). The station s is the arc length of c from the point of the polyline closest to `point`; `z_min`, `z_max` and `ramp` are in s, and ds/dx = a.
- Gap, energy, force and stiffness are those above with z replaced by s. With a = 0 the w' and w'' terms drop and the stiffness is w eps [H nn^T + <g> s (I - nn^T) / r], the sphere's; on each set of nodes with the same closest segment the force is the derivative of the energy and the blocks are symmetric.
- Not smooth: a node on the inner side of a vertex that turns by theta has two closest points where it crosses the bisector. There n turns by theta (the force jumps by 2 sin(theta / 2) of its size) and s jumps by 2 r tan(theta / 2), about r theta, so inside a ramp w jumps by about w' r theta. A curve given by a few points is therefore resampled first, `resample_centreline` (cubic spline by chord length, steps of at most 0.25): theta = h / rho for spacing h and radius of curvature rho. For h = 0.25 and rho = 25 the force turns by 0.01 rad (1 % of its size) and, at r = 7 inside a ramp of 4 (largest w' = 1.5 / 4), w jumps by 0.026. Both are small next to the penalty gap's own variation; T2 of the crimp about a curve is the check that they do not matter.
- Gradients: the points are a parameter (`<name>.centreline`). The extension, the segment lengths, the arc lengths and the origin of s are formed from them on the tape in `update`; which segment is closest is held, as a contact pairing is held. dW/dc is the node's reaction shared between the two ends of its segment, plus, inside a ramp, the change of s through every segment before it.
- Cost: every node searches all segments, in the kernel (a few hundred segments for a 60 mm curve at 0.25).

What is held (`tests/test_rigid_cylinder.py`, `CentrelineForceTests` and `CentrelineCrimpTests`): a two-point centreline gives the straight cylinder's force, blocks and results to 1e-14 with an extent and ramps; the force and blocks against the formulas on segments and at vertices, inside ramps and outside the extent; the blocks are symmetric and the derivative of the force; at a vertex that turns by 0.25 / rho, the force either side of the bisector turns by theta and w jumps by w' r theta inside a ramp; the tape's derivative of a node's force with respect to the points against differences of the residual; the elastic ring (radius 11) crimped to 4 in a tube about an arc of radius of curvature 56.25 (5 times the open radius), curved from the start and resampled every 0.25, returns to its shape to 1e-6 (less a rigid motion its holds leave free: the curved tube moves the ring 0.02 along it); its crimped mean radius has the adjoint gradients of the differences of runs for the radius and for two points of the centreline. Time steps fail and are retried where the ring leaves the tube in the release, on the straight cylinder as well (11 straight, 5 about the arc, at t of about 2.85; with `min_residual` 1e-10 still 3 about the arc). That is a defect of this ring's release, present before the centreline, and the test does not hold "no failed time step". A likely cause, not shown: the ring's holds leave the rigid motion above free, so its stiffness is singular once no node presses.

*Status (December 14, 2026): kept for straight axes, not recommended for curved tracts yet.* A beam frame crimped by two such tubes about a curved centreline and released by opening them, in a model with a vessel, failed in the release: Newton steps with rotation increments of several radians took the frame through the vessel. With the frame alone (no vessel), the release takes more than 10 iterations a time step over two windows of the opening, at every time step tried (an opening of 0.22 down to 0.055 per step); the same frame about a straight axis releases cleanly. The cause is not understood. A meshed tube swept about the same curve, with edge-to-surface contact, released the same frame cleanly. A curved tract therefore uses a meshed tube for now; the setting would be reopened with a different mechanism (the edge-to-surface contact potential against an analytic tube, or a tube built from the polyline's segments).

### 13.7 The frame's density is a choice of the input: a remesh tool (December 6, 2026)

The published TPVR inputs carry the frame at about 0.1 mm per element, which FEBio's two-node `linear-beam` needs; its three-node beam and the invariant beam reach the same deployed shape with far fewer elements (section 12). `febio_warp.remesh` (`tools/remesh_frame.py` from a checkout) writes an input with the frame resampled along its struts (by a target length, or by splitting each element), the rest of the input unchanged: nodes in a node set that holds part of the frame, nodes shared with another part and corners are kept, node sets that hold the whole frame and Edge lists over it are rewritten. References it does not rewrite are refused (a discrete set or a log on a dropped node, an element set, a log or mesh data on frame elements). An Edge list keeps the weighting of the input: FEBio weights an edge node by half the length of its listed segments, and the published project 152 inputs list four frame elements twice and leave four out, so each new segment is listed as often as the original it lies in (`--edge frame` lists the frame once instead). `tools/remeshed_tpvr_baseline.json` records the remeshed baselines and `--check` rebuilds them. `tests/test_remesh_frame.py` checks the tool on the frame of `tv_small_deploy`, and the remeshed small deployments `tv_small_deploy_line2_L05`, `tv_small_deploy_line3_L05` and `tv_small_deploy_sub2` are FEBio references of their own (`tests/test_tpvr_small_deploy.py`).
