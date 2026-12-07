# Dynamics, mass damping and steps

Template for discussion, November 27, 2026 (v0.3). Nothing here is settled.

**What changed from v0.2.** That version was design only. This one comes with a first implementation for one dynamic step with alpha_f = 1: velocity and acceleration in the State, consistent mass for hex8 solids, quad4 shells and trusses, FEBio's time integration and initial accelerations, and mass damping. Two stored FEBio references are reproduced (section 6). alpha_f below 1 was design only then (built December 2, and tet4 mass November 30: the added paragraphs below). Several steps are built since and have their own note ([steps.md](steps.md)). Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Added November 28, 2026 (loads).** The constant body force (`const`, `body force`), a load curve on the `C` of mass damping, and body loads on an element set as FEBio applies them: sections 3, 4 and 6, with the suite problems `dy01`, `dy02`, `dy17`, `sh10`, `sh32` and `sh34` and three new small references.

**Added November 30, 2026 (tet4 mass).** Solids through `warp.fem` give their mass: tet4, and hex8 on request. For tet4 it is the mass of FEBio's default one-point rule, which is not the textbook consistent mass (sections 4 and 6, `bk_tet4_mass_damping`). A dynamic step and a body force on tet4 are no longer refused. The first dynamic comparison also showed that the internal force of tet4 was 3/4 of FEBio's, from the one-point rule `warp.fem` builds for a tetrahedron; that is corrected ([run_path.md](run_path.md), section 5).

**Added December 2, 2026 (alpha_f below 1).** A dynamic step with `rhoi` above 0, or `alpha` below 1, runs: FEBio's elastic domains and trusses at the configuration alpha_f x + (1 - alpha_f) x_n, mass damping at the velocity interpolated the same way, the stiffness scaled as FEBio scales it, and at alpha_f = 1/2 FEBio's stress correction that conserves the strain energy. Section 12 has what FEBio does term by term, what was built and what was measured: suite `dy10`, `dy11`, `dy13` and `dy14` and nine new small inputs agree with FEBio 4.13.0 at `e4df3f8`. Decision D3 is thereby taken up; gradients exist for alpha_f other than 1/2.

**Scope.** Implicit dynamic analysis as FEBio's solid solver does it: mass, time integration, the `mass damping` load, and several steps with features switched on by step, which [steps.md](steps.md) now covers. Both application inputs need all of it.

## 1. Summary

- **FEBio's scheme is followed exactly**: the same parameters, the same update of velocity and acceleration, the same scaling of the mass matrix.
- **State grows by two arrays.** Velocity and acceleration sit beside the displacement, one 3-vector per entry of the field table. A step is still a function from one State to the next.
- **Mass costs no new matrix pattern.** A domain's mass blocks couple the same node pairs as its stiffness blocks. They are computed once and added into the slice the domain already owns.
- **Mass damping becomes one block product.** Its force is C times the mass blocks of the parts of its element set times the velocity. FEBio applies a body load to the whole of every part its element set touches, and so does this code (section 4).
- **Mass damping is a third approximate tangent, and the first deliberate deviation.** FEBio's stiffness for it is not the derivative of its force, and its shell domain adds it with the opposite sign of its solid and truss domains. Newton here uses the derivative by default, which is also what the adjoint needs: the same solution in a quarter to a half of the iterations on the two reference cases. FEBio's form is kept as a setting and reproduces FEBio's iteration counts (decision D4).
- **The FEBio test suite covers most of this**: one-element dynamic solids and shells, two-step problems, and trusses with mass damping. It has no simple problem at the time integration setting both applications use, so one small input should be added.

## 2. One dynamic step

```mermaid
flowchart TB
    prev(["State n<br/>u, v, a"]) --> guess["Start of step<br/>u unchanged<br/>v, a from the update rule"]
    guess --> upd["Update<br/>v and a from u (one kernel)<br/>domains: kinematics and material"]
    upd --> res["Residual<br/>loads + contact - internal force<br/>- M (alpha_m a + (1 - alpha_m) a_n)<br/>- C M v on damped sets"]
    res --> tan["Tangent<br/>K + alpha_m / (beta dt^2) M<br/>+ damping stiffness"]
    tan --> solve["Mask, linear solve, increment"]
    solve --> conv{"Converged ?"}
    conv -- no --> upd
    conv -- yes --> next(["State n+1<br/>u, v, a committed"])
    conv -- "failed" --> cut["Cut the step, restart from State n"]
    cut --> guess
```

## 3. What FEBio does

From `FEBioMech/FESolidSolver2.cpp`, `FEElasticSolidDomain.cpp`, `FEElasticShellDomain.cpp` and `FEMassDamping.cpp` at `e4df3f8`.

| Item | FEBio |
| --- | --- |
| Parameters | `rhoi`, `alpha`, `beta`, `gamma` on the solver. Default `rhoi` is -2, which means: use `alpha`, `beta`, `gamma` as given (defaults 1, 0.25, 0.5) |
| `rhoi` in [0, 1] | alpha_f = 1/(1 + rhoi), alpha_m = (2 - rhoi)/(1 + rhoi), beta = (1 + alpha_m - alpha_f)^2 / 4, gamma = 1/2 + alpha_m - alpha_f |
| Acceleration | a = (x - x_n)/(beta dt^2) - v_n/(beta dt) + (1 - 1/(2 beta)) a_n |
| Velocity | v = v_n + ((1 - gamma) a_n + gamma a) dt |
| Shell | The same two formulas for `shell displacement` and its rates |
| Start of a step | Displacement kept; a and v from the formulas with x = x_n |
| Inertial force | Consistent mass with the reference density, on alpha_m a + (1 - alpha_m) a_n |
| Mass in the stiffness | The mass matrix scaled by alpha_m / (beta dt^2) |
| Where stress is evaluated | At the deformation alpha_f F + (1 - alpha_f) F_n |
| `mass damping` | A body force C v per unit mass on an element set. Its stiffness is C/dt per unit mass, which FEBio adds to the tangent in a static step too, where the force is zero ([steps.md](steps.md)) |
| `const`, `body force` | A constant vector f per unit mass, each component of `const` on a load curve of its own. The domains add minus rho f to the residual (`FEElasticSolidDomain::BodyForce`, `FEElasticShellDomain::ElementBodyForce`, `FELinearTrussDomain::BodyForce`), so the load acts along minus f. No stiffness. It acts in a static analysis too |
| Steps | Each `FEAnalysis` activates its own boundary conditions, loads and contact on top of the global ones when it starts, and deactivates them when it ends |

Two consequences for the first targets.

- Both application inputs set `rhoi` to 0, so alpha_f = 1, alpha_m = 2, beta = 1, gamma = 1.5. With alpha_f = 1 the stress is evaluated at the end of the step, as in a static step. The interpolated deformation (alpha_f below 1) is not needed by either input. Four small suite problems set `rhoi` to 1, which gives alpha_f = alpha_m = 1/2, so it is needed to use them (decision D3).
- FEBio's damping stiffness C/dt differs from the derivative of the damping force, which is C gamma/(beta dt): 1.5 C/dt at `rhoi` 0, and 2 C/dt at the defaults.
- FEBio's domains add the damping stiffness with different signs. With K_b = `bf.stiffness(mp)`, which is -C/dt for mass damping: `FEElasticSolidDomain::BodyForceStiffness` forms K_b times (-H_a H_b rho J0) and `FELinearTrussDomain::BodyForceStiffness` subtracts K_b, so both add +C/dt M; `FEElasticShellDomain::ElementBodyForceStiffness` adds K_b rho J0 M_a M_b, which is -C/dt M. Read from the source at `e4df3f8` and confirmed by iteration counts (section 6). Whether the shell sign is intended is a question for Steve.

## 4. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| State | `State` holds `u`, `v`, `a`, each one 3-vector per entry | Same layout as the unknowns; the update of v and a is one kernel over entries with no host round trip |
| Mass | Each domain computes its consistent mass once when the system is built, in the (row, column) order of its stiffness blocks, as one number per block (`Term.mass_coefficients`). The system keeps them beside its block buffer (`System.set_dynamics`). Built: hex8, quad4 shell (as the brick it is run as), truss, and tet4. Springs have none, as in FEBio. tet4 follows `FEElasticSolidDomain::MassMatrix` at the element's own integration rule, which for tet4 is one point by default (`FE_TET4G1`, set in `FEBioXML/FEModelBuilder.cpp`): every shape function is 1/4 there and the weight is the volume V, so every entry of an element's mass is density V / 16, where the textbook consistent mass has density V / 10 on the diagonal and density V / 20 off it. The total mass and the row sums (density V / 4 per node, what a body force acts through) are the same in both. Since December 2, 2026 tet4 runs on the dedicated kernels by default, where this mass comes from the same function as that of hex8 with the tet4 tables (`consistent_mass`, `elements/brick8.py`); the two routes give the same mass to round-off (`tests/test_tet4_dedicated.py`). A solid through `warp.fem` has one block per pair of nodes that share an element, not one per element and node pair, so the element masses are summed into those blocks (`FemSolidDomain.mass_coefficients`), and the domain gives its row sums itself (`lumped_mass`). `tet_integration` GAUSS4 is not read A truss also writes its mass from its area array at every update (`Term.write_mass`), so its mass follows a changed area and carries a gradient to it | The pattern is unchanged and the mass is constant, except that of a truss whose area is changed. Adding it to the tangent is one scaled add into the domain's slice of the block buffer |
| Constant body force | A term (`loads/body_force.py`) that holds, for every entry of the parts it acts on, the row sum of the consistent mass, taken once on the host when the system is built (for a truss part at every update, from its area array: [deviations.md](deviations.md), row 23). Its residual is one launch: minus that number times the vector times the load curve value of each component. The vector is a device array and a parameter of the system. It acts on the whole of every part its element set touches, as FEBio does, and only on parts whose mass is built | For a constant force the row sum is FEBio's integral exactly, since the shape functions sum to one at every integration point; for the shell, run as a brick, it covers FEBio's split between the two faces. No element code, and nothing through the block buffer, so a static model needs no mass blocks |
| Inertial force | The mass blocks applied to alpha_m a + (1 - alpha_m) a_n | One block product, the same kernel the tangent product already uses |
| Mass damping | Not a term of its own in the template: its C is given to the system, which applies it through the mass blocks of the part. With an element set the load acts on the whole of every part its element set touches, as FEBio does (below the table). Each load keeps its C as a device array of one number, a parameter of the system (`"load name.C"`), with its own copy of the mass on the blocks it acts on; a load curve on C is a factor passed beside it at each time, in the force and in both tangents, as FEBio reads its current C in both (`System.set_dynamics`, `DampingLoad`). Force C M_set v; Newton tangent (C/dt) M_set as FEBio; exact tangent C gamma/(beta dt) M_set | FEBio integrates density times shape function times C v, with v interpolated from the nodes, which is C M v. No new element code. Confirmed on `bk_mass_damping` and `sh_lee_sacks_pressure` (section 6) |
| Time integration | A small settings object read from the solver record, giving alpha_f, alpha_m, beta, gamma by FEBio's rules | One place for the rules above |
| Steps (built since; [steps.md](steps.md)) | `run` loops over the model's steps. Each step has a list of active terms and boundary condition records; the field table's masks are rebuilt between steps, the matrix pattern is not | Masking was chosen so that a change of boundary conditions renumbers nothing |
| Time step controller | Unchanged from the run path; a rejected attempt restarts from State n | State n is kept until the new state converges |

**A body load on an element set acts on whole parts.** `FEBodyLoad::SetDomainList` keeps the domain list of the element set, and `FEBodyForce::LoadVector` and `StiffnessMatrix` call each of those domains, which loop over all their elements. The set itself is passed on only to parameters given as a map over elements. So `mass damping`, `const` or `body force` on a set that holds some elements of a part acts on the whole part. Checked with FEBio 4.13.0 at `e4df3f8`: on a part of two hex8, mass damping on the lower element, on the upper, and on the part give the same log to its 12 digits and the same 280 iterations. A part list, named as `elem_set="@part_list:Name"`, is an element set of whole parts in FEBio ([model.md](model.md), section 4), so the load acts on each part of the list; FEBio's log for one load on a list of two truss parts is, digit for digit, that of one load per part (`tests/test_part_lists.py`). This code does the same (`loads/body_load.py`), and the coverage report says so where a set is part of a part, since a reader of the input may expect the load on the named elements only. Whether FEBio intends the whole domain is question 7 of [deviations.md](deviations.md). Decided on November 28, 2026: the meaning of `elem_set` stays FEBio's, so that an input gives the same model in both codes, and a load on some elements only is not offered by reading the set name differently. When an input needs it, the form is one value per element in a device array (C per element, or a force vector per element), filled uniformly over whole parts by default, which is FEBio's result. A mask is then the special case of zeros and ones, and the array carries a gradient element by element, which a yes-or-no mask would not. For `body force` the values would be read from FEBio's own input for it, `force` as a map over elements, which `SetDomainList` passes the set to (read from the source, not yet checked with a run); FEBio's `C` is one number, so an array for it would be set from this code's side and get a row in deviations.md. The mass blocks are ordered by element, so it is one multiply in `lumped_mass` (`loads/body_force.py`) and one in `System.set_dynamics`. Not built now: no current input needs it.

**Alternative considered.** Lumped mass on the diagonal. It would be cheaper and would improve the conditioning of the matrix, but FEBio uses consistent mass, so results would not match the reference. It could be offered later as an option of the faster tier.

## 5. What Warp provides

| Piece | Use |
| --- | --- |
| The block buffer and pattern map of the run path (`bsr_set_from_triplets` with a map, then `bsr_set_from_mapped_values`) | Mass enters the tangent through the same map |
| `bsr_mv` | Inertial and damping forces as block products |
| Kernels over entries | The v and a update, differentiable by the tape as written |

## 6. Initial explorations

In double precision, on CPU and on a GPU (Quadro RTX 8000, `cuda:0`), against FEBio results that were stored before this code existed (FEBio 4.13.0, provisional source build).

| Explored | Result | Where |
| --- | --- | --- |
| `bk_mass_damping`: one hex8, a pressure stepped on at time zero, mass damping, 200 steps | Displacement, velocity and stress agree with FEBio to 6e-14 over the whole run. The run starts from FEBio's initial accelerations (M a = F at time zero) | `tests/test_dynamics.py` |
| `sh_lee_sacks_pressure`: 36 quad4 shells, isotropic Lee-Sacks, pressure ramp, mass damping, 100 steps. The valve setting in small | Displacement and stress agree to 3e-8 relative at the input's `dtol` of 1e-7, where both codes stop on a linearly converging iteration. With `dtol` 1e-10 in both, the displacement agrees to 6e-13 (FEBio 4.13.0 run on the GPU workstation; not a stored reference) | Same |
| Exact tangent of a dynamic step (mass and damping included) against central differences of the residual | Agrees to 1e-7. It differs from the Newton tangent by (gamma/beta - 1) C M / dt, as section 3 says, and by the antisymmetric part of the pressure stiffness | Same |
| Newton iteration counts against FEBio (4.13.0 at `e4df3f8`, run on the GPU workstation), with the damping stiffness of that version (`damping_tangent = "febio-4.13"`) | `bk_mass_damping`: 902, FEBio 902. `sh_lee_sacks_pressure`: 1400, FEBio 1397 | Same |
| FEBio with the corrected damping stiffness (commit `95263fa`; a build at `e71ed38`, December 2, 2026) against the default here, `"exact"` | The same iterations and convergence norms in a dynamic step, and results to 2e-12: [the table below](#febio-with-the-corrected-damping-stiffness) | Run once; `tests/test_dynamics.py` holds 416 on `bk_mass_damping` |
| The three damping stiffnesses Newton can use, same two cases, total iterations | Shell case: the form of FEBio 4.13.0 1400, the sign of the solid for all domains 744, the derivative 325. Solid case: 902, 902, 416. The solutions agree within the tolerance of the input | Same |
| Gradient through one dynamic step: a displacement of the shell patch with respect to every parameter of the system, adjoint against central differences | Agree to 1e-4 relative, the test tolerance. The step starts from rest with no load at time zero, so the start does not depend on the parameters | Same |
| Suite `dy16` (trusses with mass) and `dy07` (40 hex8), against the suite's stored values | FEBio's 100 steps and its 276 and 200 iterations (observed equal); solution norm to 1.4e-5 and 4e-7 with full Newton, `nonlinear="newton"` (FEBio ran them with BFGS at `dtol` 1e-3), and to 2e-13 with FEBio's strategy | Same, with `FEBIO_TEST_SUITE` set |
| Constant body force, suite `dy01` (one hex8), `sh32` (one quad4 shell) and `sh34` (40 quad4 shells, 200 steps), all dynamic with `max_ups` 0 | FEBio's steps and iterations (10 and 10, 10 and 10, 200 and 596; observed equal on CPU and on `cuda:0`, `sh34` in 15 runs there), solution norm to 2e-12. `dy01` also settles the sign: FEBio 4.13.0 ends with every node at uz = -0.5 for `z` = 1 | `tests/test_febio_suite.py`, with `FEBIO_TEST_SUITE` set |
| Constant body force where FEBio ran BFGS: suite `sh10` (shells, static), `dy17` (trusses, 1000 steps, with mass damping) and `dy02` (a hex8 beam, 168 steps) | With the value of FEBio 4.13.0 in every area (`**FEBIO_4_13`), FEBio's steps and iterations (11 and 53; 1000 and 3,208; 168 and 491; observed equal on CPU and on a GPU) and its norm to 3e-12 (the test asks for 1e-10). `dy17` needs the mass damping tangent of 4.13.0 for that: with FEBio's strategy and the exact damping tangent it takes 2,526 iterations, which is what FEBio at `e71ed38` takes, in every time step. With full Newton (`nonlinear="newton"`), `sh10` and `dy17` agree on the norm to 2e-9 and 2e-8; `dy02`, an undamped motion followed at `dtol` 1e-3, ends 1.5e-3 away on that path and is compared on FEBio's path only. With both codes on full Newton at `dtol` 1e-9, its nodal displacements at the end agree to 2e-11 | Same; the tight comparison was run once (FEBio 4.13.0 at `e4df3f8`) |
| `bk_body_force`: two hex8, static, a ramped `const` body force with components on two load curves and a prescribed face | Displacement, reaction force and stress of every state agree with FEBio to 1e-10 in the test (1e-12 was observed, the last digit of FEBio's log), and the 30 iterations are FEBio's. At a prescribed component the reaction counts the body force, as FEBio's does | `tests/test_body_force.py` |
| A free body under a constant body force, on a solid, on shells, and on shells with trusses | u = -f t^2/2 and v = -f t at every step, to 1e-10 | Same |
| `bk_mass_damping_ramped`: the block of `bk_mass_damping` over 100 steps with C on a load curve (0 at the start, 1 at t = 4, 0.25 at t = 10) | Displacement, velocity and stress agree with FEBio to 1e-10 (the test's tolerance; FEBio's log has 12 digits), and with FEBio's damping stiffness the 559 iterations equal FEBio's (observed on CPU and in 20 runs on `cuda:0`; the test allows 3) | `tests/test_parameter_load_curves.py` |
| Gradient of a displacement with respect to C, the value of the input, through five steps with C on its curve, adjoint against central differences | Agree to 1e-6 relative. The reverse sweep over the stored cases now checks C too (`tests/test_sensitivity_over_steps.py`) | Same |
| `bk_element_set_loads`: two hex8 as one part, dynamic, mass damping on an element set holding the lower element and a `const` body force on one holding the upper | Displacement, velocity and stress agree with FEBio to 1e-10 and the 280 iterations equal FEBio's (observed on CPU and in 20 runs on `cuda:0`; the test allows 3). FEBio's log for the sets was observed equal, digit for digit, to its log for the same loads on the whole part; here the two runs are compared to 1e-10 | `tests/test_body_load_element_sets.py` |
| Gradient of a displacement with respect to the three components of the force, adjoint against central differences: static, and through three dynamic steps that start from FEBio's initial accelerations | Agree to 1e-6 relative | Same |
| Suite `sh58` (40 quad4 shells, nodal force on at time zero, automatic time stepping) | Without a line search: the first 14 steps have FEBio's step sizes and iteration counts, and displacements equal to the precision of the plot file; from step 15 FEBio's line search shortens steps, and the paths part (final norm 2 percent away). With FEBio's line search, built since: FEBio's 105 steps and 435 iterations, final norm to 3e-7 | `tests/test_febio_suite.py` |
| Initial accelerations on shells (`sh58`: a load on at time zero, both faces of the shell in M a = F) | Step 1 agrees with FEBio to 1e-8 | Same check |
| The kinematic update against FEBio's formulas; the parameter rules for `rhoi` -1, 0, 1 and the defaults | Agree | Same |
| A model with `rhoi` 1 (alpha_f = 1/2) | Refused by the coverage report until December 2, 2026; it runs since (section 12) | `tests/test_alpha_f.py` |
| FEBio's parameter rules, kinematic update, mass scaling and damping stiffness | Read from source and written out in section 3 | `FESolidSolver2.cpp`, `FEMassDamping.cpp` at `e4df3f8` |
| Time integration settings of the two application inputs | Both `rhoi` 0 | The input files |
| Time integration settings across the suite | Of 44 dynamic problems in the solid module, 25 use the default parameters; `rhoi` is 1 in eight, four of them one-element problems; `rhoi` is 0 in four, all with rigid bodies | Suite at `986005f` |
| Static steps with FEBio's time stepper | Same step sequence as FEBio | Run path note |

## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| D1 | Mass | (a) Consistent, as FEBio. (b) Lumped | (a) for the reference tier. (b) as an option of the faster tier later | Steve; Warp team for (b) |
| D2 | Where velocity and acceleration live | (a) In `State`, as arrays per entry. (b) On nodes of the model, as FEBio | (a). It is what lets a step be replayed for the adjoint | Steve, Warp team |
| D3 | Stress at an interpolated deformation (alpha_f below 1) | (a) Build it now, to use suite problems `dy10`, `dy11`, `dy13`, `dy14`. (b) Reserve it; start with suite problems at default parameters | (b) first, then (a). The applications do not need it; the suite does. (a) is built since December 2, 2026 (section 12) | Steve |
| D4 | The stiffness Newton uses for mass damping. FEBio's is C/dt per unit mass, which is not the derivative of the damping force, C gamma/(beta dt); and FEBio's shell domain adds it with the opposite sign of its solid and truss domains (section 3) | (a) FEBio's form, per domain, for Newton; the derivative for the adjoint. (b) C/dt with one sign for all domains. (c) The derivative for both | (c) as the default: one tangent for Newton and the adjoint, and 325 iterations where the form of FEBio 4.13.0 takes 1400 on the shell case (416 against 902 on the solid). **Settled, December 2, 2026:** FEBio has (c) since its commit `95263fa` (Steve Maas, issue 70: the sign in the shell domain was not intended, and the stiffness is now the derivative), so (c) is FEBio's value and no longer a deviation; confirmed with a build at `e71ed38` ([below](#febio-with-the-corrected-damping-stiffness)). **Revised, December 6, 2026:** FEBio's stiffness is the derivative on solids and shells only: its truss domain leaves alpha_f out, and in a static step it adds C gamma/(beta dt) where the derivative is zero. The default is now `"febio"`, which follows both, so a run takes FEBio's iterations and time steps (on a valve input with damped chords, the derivative left FEBio's path in the second time step); (c) is `"exact"`, the preset of this code, and the adjoint always uses it ([deviations.md](deviations.md), row 1). (a) stays available as `System.damping_tangent = "febio-4.13"` and is what the comparisons of iteration counts with the stored references of 4.13.0 use. Against 4.13.0 the automatic time stepper, which follows iteration counts, can choose other step sizes with (c) | Steve, Jeff |
| D5 | Step sizes in the adjoint | The time step controller's choices are treated as fixed when differentiating | As stated | Warp team |

### FEBio with the corrected damping stiffness

FEBio's commit `95263fa` (develop, December 1, 2026) makes `FEMassDamping::stiffness` the derivative of the force, C gamma/(beta dt), and gives the body force stiffness of the three shell domains the sign of the solid and truss domains. On December 2, 2026 FEBio was built at `e71ed38` beside the pinned build (same options: GCC 11.5, no MKL, skyline solver, one thread) and run on the cases that hold the damping tangent here. Iterations over the run; every run has the same time steps in all four columns. The stored references stay those of 4.13.0.

| Case | FEBio 4.13.0 (`e4df3f8`) | Here, `"febio-4.13"` | FEBio at `e71ed38` | Here, `"exact"` (the default) | Displacement, here with `"exact"` against FEBio at `e71ed38` |
| --- | --- | --- | --- | --- | --- |
| `bk_mass_damping`, 200 steps | 902 | 902 | 416 | 416 | 9.5e-13 (velocity 1.2e-12) |
| `bk_mass_damping_ramped`, 100 steps | 559 | 559 | 306 | 306 | 6.7e-13 |
| `bk_element_set_loads`, 40 steps | 280 | 280 | 120 | 120 | 6.6e-13 |
| Suite `dy17`, trusses, BFGS, 1000 steps | 3,208 | 3,208 | 2,526 | 2,526 | 3e-8 at the end, from the plot file (single precision) |
| `sh_lee_sacks_pressure`, shells, 100 steps | 1,397 | 1,397 | 273 | 325 | 2.0e-12 |
| `sh_two_step_pressure`, static then dynamic | 48 + 318 | 48 + 318 | 54 + 157 | 33 + 157 | 1.1e-8 (the static step ends at `dtol` on another path) |
| `sh_two_step_held_map`, two dynamic steps | 171 + 277 | 171 + 277 | 40 + 78 | 40 + 79 | 2.9e-12 |

- **Solids and trusses:** FEBio at `e71ed38` takes the iterations of the exact tangent here in every time step.
- **Shells:** the same iterates, with other counts. The convergence norms of each iterate agree to six digits or more between the two codes (step 13 of `sh_lee_sacks_pressure`: residual 1.701187e-04, then 2.9406e-12 there and 2.9404e-12 here). The counts differ where an iterate's residual norm is at round-off: FEBio's falls below `min_residual` (1e-20), which ends the step, and the one here stays just above it (2.5e-21 against 1.4e-20 in step 60) and takes one more iteration, in 54 of the 100 steps. With the stiffness of 4.13.0 the iteration converges linearly and never reaches that floor, which is why those counts are equal. The results agree to 2e-12 either way.
- **A static step** is what is left: FEBio adds the stiffness of the load there too, where the force is zero (question 8 of [deviations.md](deviations.md#5-questions-these-raise)), now as C gamma/(beta dt), and takes 54 iterations where 4.13.0 takes 48; the default here adds nothing and takes 33, to the same state.
- FEBio's own results move by 5e-9 to 2e-8 between the two versions on these cases, the size of the inputs' `dtol` (1e-7): with the old stiffness both codes stop on a linearly converging iteration.

## 8. Verification

FEBio test suite first (commit `986005f`), then small inputs for what the suite lacks.

| Input | Source | What it exercises | Time integration |
| --- | --- | --- | --- |
| `dy01`, `dy02` | Suite | One hex8, and a hex8 beam, neo-Hookean, constant body force. Both pass (section 6) | Default |
| `dy07` | Suite | 40 hex8, prescribed displacement. Passes (section 6) | Default |
| `sh32` | Suite | One quad4 shell, constant body force. Passes (section 6) | Default |
| `sh34`, `sh58` | Suite | 40 quad4 shells, body force or nodal force. Both pass, `sh58` with the line search (section 6) | Default |
| `dy16`, `dy17` | Suite | Trusses; `dy17` has mass damping ([trusses_and_springs.md](trusses_and_springs.md)). Both pass (section 6); `dy17` on the solution norm with full Newton, and on FEBio's counts with FEBio's value in every area | Default |
| `ms01`, `ms02`, `ms03`, `ms05` | Suite | Two steps, one static and one dynamic. All four pass ([steps.md](steps.md#12-what-was-built-and-measured)) | Default |
| `dy10`, `dy11`, `dy13`, `dy14` | Suite | One hex8 or one quad4 shell under a constant body force. All four pass (section 12) | `rhoi` 1 |
| `bk_mass_damping_rhoi05`, `bk_mass_damping_midpoint`, `bk_three_field_rhoi05`, `bk_three_field_midpoint`, `ch_truss_chords_rhoi05`, `ch_truss_chords_midpoint`, `sh_lee_sacks_pressure_rhoi05`, `sh_lee_sacks_pressure_midpoint`, `bk_tet4_mass_damping_rhoi05`, `bk_tet4_mass_damping_midpoint` | `references/small_problems` (`generate_alpha_f.py`) | What the four suite problems do not reach: a surface load, mass damping, the three-field solid, trusses, tet4, and alpha_f between 1/2 and 1 (section 12) | `rhoi` 0.5 and 1 |
| `bk_mass_damping`, `sh_lee_sacks_pressure` | `references/small_problems` | Mass damping on a solid and on Lee-Sacks shells with pressure. The suite has mass damping only on trusses | Default |
| A copy of `bk_mass_damping` with `rhoi` 0 | To add | The setting both application inputs use. No simple suite problem has it | `rhoi` 0 |
| `sh_two_step_pressure`, `bk_two_step_fix`, `bk_two_step_contact` | `references/small_problems` | Activation by step, which the `ms` problems exercise only through the analysis type: a load, a fixed condition and a contact potential that start in step 2 ([steps.md](steps.md)) | Default |

The three small load terms the suite problems above need, `nodal_load`, `nodal_force` and the constant body force, exist. Suite inputs with `max_ups` 0 are compared on iteration counts with full Newton (`nonlinear="newton"`); those with `max_ups` 10 (BFGS) on the solution norm with full Newton and on counts with FEBio's strategy, `nonlinear="input"`, the default of a run ([run_path.md](run_path.md)).

## 9. Gradients

A step solves R_n(u_n; u_{n-1}, v_{n-1}, a_{n-1}, p) = 0. The reverse sweep is in [sensitivity.md](sensitivity.md). Two points belong here.

- The v and a update is a kernel, so the tape gives its derivatives with respect to the previous state without extra code.
- `linearize(exact=True)` must return C gamma/(beta dt) M for mass damping and the true pressure and material tangents, with the same mass term as the forward solve.
- FEBio has no counterpart to check a gradient against. The check is finite differences of FEBio-Warp itself on a one-element dynamic case over a few steps ([sensitivity.md](sensitivity.md)).
- Built so far: the gradient through one dynamic step that starts from a state independent of the parameters (section 6). The exact dynamic tangent, with the mass and the derivative of the damping force, is the matrix of that adjoint solve. Gradients over several steps: the reverse sweep of [sensitivity.md](sensitivity.md), built as a first template (`sensitivity/over_steps.py`) and checked there, also with a load at time zero, whose initial accelerations depend on the load.

## 10. Reserved

- Built since (section 12): alpha_f below 1.
- Rigid body inertia, for the dilation model.
- Built since: initial velocity conditions, `velocity` and `shell velocity` ([steps.md](steps.md), section 14).

## 11. Depends on

Numbering by (node, variable), and the `Term` contract. Both are points for review in the run path note.

## 12. alpha_f below 1

Built December 2, 2026 (Handoff K, K3-1), to FEBio at `e4df3f8`. With `rhoi` in (0, 1], or `alpha` below 1 and `rhoi` outside [0, 1] and not -1, alpha_f is below 1 (section 3). `rhoi` 1 gives alpha_f = alpha_m = 1/2, beta = 1/4, gamma = 1/2: the midpoint rule.

### What FEBio does, term by term

Read where `tp.alphaf` and each domain's `m_alphaf` are used. Everything not in this table is evaluated at the end of the time step, as at alpha_f = 1.

| Term | FEBio at alpha_f below 1 | Source |
| --- | --- | --- |
| Elastic solid (hex8, penta6, tet4) | Nodes at alpha_f x + (1 - alpha_f) x_n, so F = alpha_f F_t + (1 - alpha_f) F_p; the internal force with the shape gradients, the volume and the stress of that configuration. Stiffness: the material and geometric parts of that configuration times alpha_f | `FEElasticSolidDomain::UpdateElementStress`, `ElementInternalForce`, `ElementGeometricalStiffness`, `ElementMaterialStiffness` |
| Elastic shell (quad4, tri3) | The same for both faces. Stiffness: weight, stress and tangent of the intermediate configuration times alpha_f, but the shape gradients of the end of the time step (`ContraBaseVectors(el, n, gcnt)` without alpha), where the internal force has those of the intermediate configuration | `FEElasticShellDomain::UpdateElementStress`, `ElementInternalForce`, `ElementStiffness`; `FESSIShellDomain::CoBaseVectors` with alpha |
| Three-field solid | The element volume, the pressure U'(eJ) and the point data at the intermediate configuration. Stiffness: alpha_f on the material and geometric parts, alpha_f squared on the dilatational part (each g_a is formed with a weight of alpha_f, and they enter as a product) | `FE3FieldElasticSolidDomain::UpdateElementStress`, `ElementDilatationalStiffness` |
| Truss | Length and axis at the interpolated ends; stiffness times alpha_f | `FELinearTrussDomain::Update`, `ElementInternalForces`, `ElementStiffness` |
| Inertial force | On alpha_m a + (1 - alpha_m) a_n, as before | The domains' `InertialForces` |
| Mass damping | The force reads the velocity of the material point, alpha_f v + (1 - alpha_f) v_n. Its stiffness, C/dt per unit mass, is times alpha_f in the solid and shell domains and not in the truss domain | `FEMassDamping::force`; `BodyForceStiffness` of the three domains |
| Constant body force | No configuration and no velocity: unchanged | |
| Surface loads (pressure), nodal loads, prescribed values, load curves | At the end of the time step. `FESurface::m_alpha` stays 1 in the solid module (`SetAlpha` is called by the fluid solvers only), and `FESolidSolver2::InitStep` evaluates the load curves at the current time (the intermediate time is commented out) | `FECore/FESurface.cpp`, `FESolidSolver2::InitStep` |
| Springs, beams, contact, constraints | At the end of the time step: no alpha in `FEDiscreteElasticDomain`, `FEElasticBeamDomain` (whose inertia has no alpha_m either: below), the contact interfaces or the nonlinear constraints of this code. A linear constraint set with Lagrange multipliers interpolates its multiplier (`FELinearConstraintSet::LoadVector`); rigid bodies and joints interpolate too (`FEResidualVector`, the connectors), which is K1's part | |
| alpha_f = 1/2 exactly: the stress | After the stress s of the material at F: with L = (F_t - F_p) F^-1 / dt and D = sym L, s += D ((W(F_t) - W_p) / (dt J) - s : D) / (D : D) if D : D exceeds machine epsilon. Then s : D J dt = W(F_t) - W_p: the work of the stress over the time step is the change of the strain energy. W_p is the stored energy of the start of the time step, which is zero until a time step at alpha_f = 1/2 has converged. The stiffness is not changed | The same `UpdateElementStress` functions, "adjust stress for strain energy conservation"; `PreSolveUpdate` (`m_Wp = m_Wt`) |
| alpha_f = 1/2 exactly: the three-field solid | The same correction on the deviatoric stress with the deviatoric energy, and in place of the pressure U'(eJ): (U(eJt) - U(eJp)) / (eJ (eJt - eJp)) if eJt and eJp differ by more than machine epsilon, and no pressure at all if they do not. eJt and eJp are the element's dilatation at the end and at the start of the time step. The W_p it subtracts is stored as the deviatoric energy plus U(eJt) of the step before, while the W it is subtracted from is deviatoric only. The stiffness keeps U'(eJ) and U''(eJ) | `FE3FieldElasticSolidDomain::UpdateElementStress` |

### What was built

| Piece | How |
| --- | --- |
| The interpolated configuration and velocity | One kernel after the update of v and a (`analysis/dynamics.py`, `interpolate`) writes `State.u_alpha` and `State.v_alpha`. The domains of the table read `State.domain_u`, the system's damping force `State.domain_v`; with alpha_f = 1 these are `u` and `v` themselves and nothing is formed, so a run at alpha_f = 1 launches what it launched before |
| Stiffness | `State.alpha_f` scales the blocks of the brick, three-field, tet4 and truss domains. Newton gets FEBio's tangent: for a shell the shape gradients of the end of the time step, for the three-field solid alpha_f squared on the dilatational part. `linearize(exact=True)` gives the derivative in both |
| Mass damping | Force at `v_alpha`. Newton tangent with `damping_tangent="febio-4.13"`: the C/dt of FEBio 4.13.0 with its sign per domain, times alpha_f for solids and shells and not for trusses. `"exact"`: the derivative, alpha_f C gamma/(beta dt), for every domain |
| The midpoint rule | A kernel of its own per material for the brick domain (`elements/brick_domain.py`, `update_midpoint`) and for the point pass of the three-field domain, launched only for a time step at alpha_f = 1/2. The strain energy is the `energy` every material model already has. W_p is evaluated from the displacement the time step started from, when FEBio holds it (`State.energy_reference`), and is zero otherwise |
| Outputs | Stress, strain and relative volume are those of the material points, so of the intermediate configuration, as FEBio's are (its `m_s`, `m_F`, `m_J`) |
| Coverage | `inspect` reports alpha_f and its consequences for the step. tet4 runs at every alpha_f on the dedicated kernels, which are its default since December 2. A solid through `warp.fem` (`solids="warp.fem"`, a choice of the caller and not of the input) has no place for the stress correction of alpha_f = 1/2, and the domain raises there (rhoi below 1 runs). Refused by the report: alpha_f = 1/2 on a part whose material has history, since FEBio forms the correction from the strain energy of the material (`FEViscoElasticMaterial::StrainEnergyDensity`, a function of the history) and a material with history gives no energy here (rhoi below 1 runs there too) |
| Material with history | With alpha_f below 1 the update of the history is at alpha_f x + (1 - alpha_f) x_n, with the time step of the step, and what is committed is the history computed there, not that of the end of the time step: FEBio's material point has F = alpha_f F_t + (1 - alpha_f) F_p when the material is called (`FEElasticSolidDomain::UpdateElementStress`). Gradients: the reverse sweep that carries the sensitivity of the history ([sensitivity.md](sensitivity.md), section 5) passes it to the displacement before as well as to that of the step, since the update reads both when alpha_f is below 1; checked against differences of the run on `ve_block_creep_rhoi05` through five time steps, every material parameter and every nodal force, within 1e-6 (without that line they are 15 to 20 percent off) |

### What was measured

FEBio 4.13.0 at `e4df3f8` (skyline). On CPU and on `cuda:6` (Tesla P100, cuDSS), December 2, 2026. Iterations are totals over the run, with the value of FEBio 4.13.0 in every area (`**FEBIO_4_13`).

| Input | What it adds | Iterations, here and FEBio | Agreement |
| --- | --- | --- | --- |
| Suite `dy10`, `dy11` (one hex8, isotropic elastic and neo-Hookean, constant body force, `rhoi` 1, 80 steps) | The midpoint rule and its stress correction on a solid | 160 and 160 | Solution norm to 1e-12 |
| Suite `dy13`, `dy14` (the same on one quad4 shell) | The same on a shell | 160 and 160 | Norm to 3e-12 with FEBio's shell stiffness; with the derivative in its place the counts are the same and the norm is 2e-6 away (both codes stop at `dtol` 1e-3 after two iterations a step) |
| `bk_mass_damping_rhoi05`, `_midpoint` (one hex8, a pressure stepped on at time zero, mass damping) | A surface load at the end of the step beside damping at the interpolated velocity | 277 and 277; 272 and 272 | Displacement, velocity and stress to 1e-11 |
| `bk_three_field_rhoi05`, `_midpoint` (the same block, uncoupled Mooney-Rivlin) | The three-field solid; at the midpoint its difference quotient for the pressure | 363 and 363; 1,907 and 1,907 | To 6e-11 |
| `ch_truss_chords_rhoi05`, `_midpoint` (a block on four trusses, damping on both) | Trusses, and damping on a truss | 150 and 150 for both | To 4e-12 |
| `bk_tet4_mass_damping_rhoi05`, `_midpoint` | tet4, on the dedicated kernels with FEBio's one-point rule | 595 and 595; 588 and 588 | To 3e-12; to 5e-11 |
| `ve_block_creep_rhoi05` (12 hex8 of FEBio's `viscoelastic` under a held force, `rhoi` 0.5) | A material with history at the integration points ([materials.md](materials.md)): its history is updated from the deformation gradient at alpha_f | 36 and 36 | Displacement and stress to 5e-12, CPU and GPU |
| `sh_lee_sacks_pressure_rhoi05`, `_midpoint` (36 quad4 shells, pressure ramp, mass damping, 40 steps) | The shell patch of the valve setting | 810 and 810; 927 and 926 | Displacement to 3e-9 and stress to 1e-7, at `dtol` 1e-7 on a linearly converging iteration |
| The exact tangent against central differences of the residual, alpha_f = 2/3: solid with pressure and damping, three-field solid, trusses, shell patch, tet4 | | | 1e-7 relative, the accuracy of the differences |
| The gradient of a displacement with respect to every parameter through five time steps at alpha_f = 2/3, reverse sweep against central differences of the run | | | Within 1e-6 relative |

Three things in FEBio that these runs showed, for Steve. None is followed differently here: Newton gets FEBio's tangent in each case.

- **The shell stiffness at alpha_f below 1 is not the derivative of the shell's internal force**: the shape gradients are those of the end of the time step in one and of the intermediate configuration in the other. At the tolerances of the small inputs (`dtol` 1e-7, `etol` 1e-12) FEBio's iteration on the shell patch then converges linearly and stops with "Max nr of reformations reached" in the second time step with `max_refs` 25; with 2,000 allowed it takes 810 iterations for 40 time steps. The three inputs this affects set `max_refs` to 2000.
- **The dilatational stiffness of the three-field solid has alpha_f squared.** The derivative has alpha_f once.
- **The midpoint rule on the three-field solid** subtracts a stored energy that holds the volumetric part from one that does not, and its stiffness is far from the derivative of its stress: 1,907 iterations for 40 time steps of one element, and "Max nr of reformations reached" in time step 14 with `max_refs` 25.

A beam was run too, not as a stored case: `bm_spun_arm` with `rhoi` set, against FEBio 4.13.0 with MKL Pardiso (the input asks for a non-symmetric matrix). At `rhoi` 0.5 (alpha_m = 1): 585 iterations in both, the displacements of the last state to 2e-12. At `rhoi` 1 (alpha_m = 1/2): 587 in both and the last state 3e-3 apart; at `rhoi` 0 (alpha_f = 1, alpha_m = 2), which ran before this section: 581 in both and 7e-3 apart. The cause is the beam's mass and not alpha_f: FEBio's beam takes its translational inertia on the acceleration of the end of the time step (`mp.m_dpt = mp.m_at * A_rho`), and this code applies the mass of every domain to alpha_m a + (1 - alpha_m) a_n. So a beam with alpha_f below 1 is refused unless alpha_m is 1; `rhoi` 0 on a beam is left as it was and is a point for [beams.md](beams.md).

### Gradients

- **alpha_f other than 1/2.** The interpolation is a kernel that a tape passes through, and the exact tangent is the derivative, so the reverse sweep covers such a run: the residual of a step now reads the state before it through the configuration of the domains and the velocity of the damping as well as through the inertia, and the tape of the step passes all three back (`sensitivity/over_steps.py`). The adjoint needs the State the run made, which carries the intermediate configuration; a State read from a file does not, and is refused.
- **alpha_f = 1/2.** No gradient: the stress correction is in no tangent, FEBio's or this code's, so there is no exact tangent to solve the adjoint with, and `run_gradient` refuses. On a neo-Hookean block the tangent without the correction is 1e-5 relative from the derivative, so a gradient computed with it would be close and not right; it is not offered.
- **Forward sensitivities** (`run_sensitivity`) are not built for alpha_f below 1 and say so: their columns carry the dependence on the state before through the inertia and the damping only.

### FEBio `develop`, and what it changes here

At `e71ed382`, four commits past the pin. Of these, `95263fae` touches this section, and since December 2, 2026 its two changes are FEBio's value in this code (`damping_tangent="febio"` since December 6, 2026, `"exact"` before; decision D4), with the forms of 4.13.0 kept as `"febio-4.13"`:

- `FEMassDamping::stiffness` becomes gamma C / (beta dt), and the shell domain adds the body force stiffness with the sign of the solid. With the alpha_f the solid and shell domains already have on it at the pin, FEBio's Newton tangent for mass damping is then alpha_f gamma C / (beta dt) per unit mass on solids and shells, which is the derivative and what `"exact"` gives. On trusses it is gamma C / (beta dt), without alpha_f, so not the derivative when alpha_f is below 1: there `"exact"` has the derivative and is not FEBio's.
- The alpha_f that the commit adds to a body force stiffness is in the EAS and ANS shell domains, which this code does not have. The elastic shell domain, the one built here, has that factor at the pin already.
- The shell stiffness, the dilatational stiffness and the midpoint correction are as at the pin.

The references of this section are of 4.13.0 and are compared with `"febio-4.13"`. FEBio at `e71ed382` was not run on them.

## 13. A traction, and a pressure that varies over the surface

December 6, 2026 (Handoff AG, piece AG5). Two surface loads beside the follower pressure, read from FEBio develop at `a2a2bda` and compared with it (MKL Pardiso).

### What FEBio does

| Load | FEBio | Load vector on node a | Stiffness |
| --- | --- | --- | --- |
| `traction` | `FETractionLoad`: `scale` (default 1, the parameter that takes the load curve), `traction` (a vector, default zero), `shell_bottom`, `linear` | sum_n w_n H_a (scale lc) t \|dx/dr x dx/ds\|: a fixed direction times the area at the point, of the current facet, or of the reference facet with `linear` 1. With `shell_bottom` on the back face, t reversed | None. `StiffnessMatrix` is empty, also with `linear` 0, where the load does depend on the solution through the area (a TODO in the source says so) |
| `pressure` given as a map | `<pressure type="map">name</pressure>`: `FEMappedValue` on a `SurfaceData` of the load's surface. The map is an `FESurfaceMap` in its default storage `FMT_MULT`: as many values per facet as the largest facet of the surface has nodes; a row of one value fills them all (`FEBioMeshDataSection4::ParseSurfaceData`). At a point, sum_j H_j v_j over the facet's nodes (`FESurfaceMap::value`) | As the pressure, with p the value at the point times the load curve | As the pressure, with the same value at the point |
| `pressure` given as math | `type="math"`, or a text that is not a number (the reader then takes "math"): `FEMathValue`, a function of X, Y, Z, the reference position of the point (`m_r0`, set by `FESurface::Init`, on the back face with `shell_bottom`), and t, the current time | The same | The same |

### What was built

- `loads/traction.py`, a term of its own on the shape tables and tangents of `loads/pressure.py` (quad4 and tri3 facets, one surface or mixed). Newton gets zero blocks, as FEBio has no stiffness, so the iterations are FEBio's. `linearize(exact=True)` returns the derivative of the load, the change of the area, -w H_a (scale lc) t (x) [Gr_b (dx/ds x n) + Gs_b (n x dx/dr)], for the adjoint (checked against central differences).
- `loads/pressure.py` takes a value per point: `values` (F, 4), the value at each integration point (1 for a number, a math expression evaluated there) or, for a map, the values at the facet nodes interpolated in the kernel. The pressure scale is then 1, as FEMappedValue and FEMathValue take the load curve alone. A number runs as before, to the bit (its values are exactly 1). A math expression is evaluated on the host (`model/math_expression.py`, `compile_point_function`), again at each new time if it names t.
- The reader takes the rows of a `SurfaceData` by `lid` whatever their tag, as FEBio does; FEBio Studio writes `<face>`, and the writer now does too. A scalar `SurfaceData` is reported as a surface map in the coverage report.

### Refused

A traction given as a map or math (`FEParamVec3` with another valuator) or with a load curve on `traction`; a map on another surface than the load's (FEBio would read it by facet number and not check); a map of another storage (`FMT_NODE`) or from a generator (`type` on the `SurfaceData`); rows of one value and rows of several in one map; a math expression with a name other than X, Y, Z, t (FEBio would look it up among parameters and mesh data maps).

### What was measured

FEBio develop at `a2a2bda` (MKL Pardiso, 8 threads), cases of `references/small_problems/generate_loads_initial.py`, references in `febio_dev/`, ten static time steps each (`tests/test_traction_and_pressure_maps.py`):

| Case | What it holds | Iterations per time step, FEBio and here | Agreement (CPU and Quadro RTX 8000) |
| --- | --- | --- | --- |
| `bk_traction_hex8` | One hex8, traction on a face | 6, 6, 8, 9, 9, 10, 11, 12, 12, 13; the same | Displacement 1.0e-12, stress 1.9e-12 of the largest value |
| `bk_traction_tet4` | Six tet4, traction on two tri3 facets | 5, 5, 6, 6, 7, 7, 8, 8, 8, 9; the same | 1.1e-12, 2.5e-12 |
| `bk_traction_linear_patch` | 2 x 2 x 2 distorted hex8, `linear` 1 | 4 (seven time steps), then 3; the same | 7.0e-13, 1.6e-12 |
| `sh_traction_bottom` | 18 tri3 shells, `shell_bottom` 1 | 4, 3, then 4; the same | 1.3e-12, 1.6e-12 |
| `bk_pressure_map_hex8` | One hex8, a map value per facet node | 4, 6, 6, 7, 8, 8, 9, 9, 10, 11; the same | 3.4e-12, 5.0e-13 |
| `bk_pressure_map_patch` | 2 x 2 x 1 hex8, a map value per facet | 4, 5, 5, 6, 6, 7, 7, 7, 8, 8; the same | 9.1e-13, 5.3e-13 |
| `bk_pressure_math_tet4` | Six tet4, 0.05*(1+X)*(1-0.3*Y)+0.02*t | 4, 5, 5, 6, 6, 7, 7, 8, 8, 9; the same | 5.2e-13, 1.4e-12 |
| `bk_pressure_math_untyped` | 2 x 2 x 1 hex8, 0.02+0.1*X*Y without a type | 4, 5, 5, 6, 6, 6, 6, 7, 7, 8; the same | 9.8e-13, 6.7e-13 |

Two FEBio test suite inputs became runnable and agree with the values the suite stores (with `**FEBIO_4_13`): `ma14` (a traction, 10 steps, 60 iterations, norm 2e-13 from FEBio's) and `mi36` (a math pressure, 10 steps, 20 iterations, 7e-13). The other suite inputs with a traction (`ar02`, `mg01`, `ma16`, `mi38`, `te02`, `te04`, `te05`) need other pieces (mesh adaptation, materials, the `ut4-solid` domain, `fixed normal displacement`); the suite has no pressure map.

### Gradients

- Traction: with respect to the three components of `traction` and to `scale` (adjoint against central differences, 1e-6), through the exact tangent above.
- Pressure: with respect to the scale, as before, and for a map with respect to every value of the map (`"<load name>.values"`, adjoint against central differences, 1e-6). A math expression has no gradient of its own.

