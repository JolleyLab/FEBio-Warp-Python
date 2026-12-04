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

**Not built.** More than one turn of a node (MJ, December 2: probably not needed; to be looked at only if a device asks for it). A curved reference. Three-node elements. A hand-derived geometric stiffness. Crossings in a braid are not planned (MJ, December 2).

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

### 13.3 Friction: a first design, not built

Why it matters here: a covered frame does not slide in the vessel as a bare one does, so where it lands depends on the path of the release (it is deployed progressively from a sheath), and its resistance to migration is friction. Without friction the deployed position along the vessel is set by geometry alone.

- **The law.** Coulomb, regularized: at each contact point a tangential traction t_T = eps_T (slip since the point stuck), capped at mu times the normal traction, with the slip measured on the surface the point is in contact with. This is what FEBio's sliding-elastic has (its `fric_coeff`), and what the penalty contact here would get.
- **It is history.** The stick point of each contact point is a state that the step updates and commits, exactly as a fiber's martensite fraction is: committed and trial arrays per point of the edge, held by each State. The mechanism of [materials.md](materials.md) and section 12 carries it, and the reverse sweep differentiates it like any other history, with the stick or slip branch of each point held as the forward run found it.
- **What it costs.** The tangent is no longer symmetric in slip. The stick-slip switch is one more corner (5.5 of the nitinol note), next to the contact's own; a smoothed friction law (a tangential traction that saturates smoothly) is the form for optimisation. The slip is measured on a facet, so a point that moves from one facet to the next has to carry its stick point with it.
- **The order.** After the cover as a surface is decided, since friction between cloth and tissue is between two surfaces. For that route the friction exists: FEBio's `sliding-elastic` between two deformable bodies, with stick and slip, came to `main` on December 3 (`contact/sliding_pair.py`), after this section was first written; its gradients are to be checked before it is relied on in a sweep. Friction of the wire itself, on the edge contact of section 12, is what the design above is for.

### 13.4 Steps toward a beam-based TPVR expansion

Each a small piece with its tests; none started beyond the first.

| # | Piece | Needs |
| --- | --- | --- |
| T1 | The ring in a vessel, with gradients | Built (13.1) |
| T2 | A crimping tool that is moved: a cylinder of facets with a `normal displacement`, in contact with the ring, in place of crimping forces | The penalty contact against a surface whose motion is prescribed (it is a surface like any other); the release as the tool opening, or sliding off axially as a sheath does |
| T3 | A frame of several rings joined by connectors, and its generator (crowns, rows, strut length, wire radius as arguments), so that frame geometry is a set of numbers | Beam nodes shared by more than two elements, which the element allows; the reference positions as parameters carry gradients already |
| T4 | A vessel that is not a straight tube: a curved and tapered one, generated | Nothing new |
| T5 | The vessel material: neo-Hookean, then HGO with fibers, then prestretch | All on `main` for solids; the prestrain constraints for a vessel that is in equilibrium as imaged |
| T6 | A dynamic release with mass damping, as the open TPVR inputs are run | The beam's dynamics (built); a dynamic step followed by a static one is on `main` |
| T7 | The cover, and then friction | 13.2 and 13.3 |
| T8 | A comparison with one of the open tet-meshed TPVR inputs: the same frame as beams and as tets, in the same vessel | The effective-modulus frame of the open inputs as the tet reference; a statement of what is expected to differ (a beam has no section deformation) |

T2 and T3 come first: they make the crimp robust and the frame real. The inverse problem of the nitinol note (the vessel's properties from the deployed shape) can be tried on T1 already.
