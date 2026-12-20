# Dynamics, mass damping and body loads

Implicit dynamic analysis as FEBio's solid solver does it: time integration, mass, initial
accelerations, the `mass damping` load and the constant body force; alpha_f below 1 (section 12);
and two surface loads (section 13). It leans on [steps.md](steps.md) (several steps, a static step
after a dynamic one, initial velocities), [sensitivity.md](sensitivity.md) (the reverse sweep) and
[run_path.md](run_path.md) (the time step). Rigid body inertia is in
[rigid_bodies.md](rigid_bodies.md), beam inertia in [beams.md](beams.md). The form is in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **FEBio's scheme, followed**: the rules of `rhoi`, `alpha`, `beta`, `gamma`; the update of velocity
  and acceleration; the inertial force on alpha_m a + (1 - alpha_m) a_n; the mass times
  alpha_m / (beta dt^2) in the tangent; initial accelerations from M a = F.
- **Velocity and acceleration are arrays of the State** (D2), one 3-vector per entry of the field
  table. A step is a function from one State to the next.
- **The mass adds no matrix pattern.** Each domain gives its consistent mass (D1) as one number per
  stiffness block, applied through the blocks already there.
- **Mass damping and the constant body force have no element code.** Damping is C times the mass
  blocks of its parts times the velocity; the body force is the row sums of that mass times the
  vector. On an element set both act on every part the set touches, as in FEBio.
- **The Newton tangent of mass damping is FEBio develop's** (`damping_tangent="febio"`, D4). The
  adjoint always uses the derivative.
- **Refused:** alpha_f = 1/2 with a material with history or on a solid through `warp.fem`; alpha_f
  below 1 with a rigid body that has unknowns, an invariant beam, or a beam where alpha_m is not 1; a
  `three-field-shell` part in a dynamic step; a body force that varies in space; gradients through
  the midpoint rule.

## 2. One dynamic step

```mermaid
flowchart TB
    prev(["State n<br/>u, v, a"]) --> guess["Start of step<br/>u kept; v, a from the update"]
    guess --> upd["Update<br/>v, a from u (one kernel);<br/>u_alpha, v_alpha if alpha_f < 1;<br/>domains: kinematics and material"]
    upd --> res["Residual<br/>loads + contact - internal force<br/>- M (alpha_m a + (1 - alpha_m) a_n)<br/>- C M v_alpha on damped parts"]
    res --> tan["Tangent<br/>K + alpha_m / (beta dt^2) M<br/>+ damping stiffness (D4)"]
    tan --> solve["Mask, linear solve, increment"]
    solve --> conv{"Converged ?"}
    conv -- no --> upd
    conv -- yes --> next(["State n+1"])
    conv -- "failed" --> cut["Cut the step, restart from State n"]
    cut --> guess
```

## 3. What FEBio does

Our reading of FEBio at `e4df3f8` (4.13.0): `FEBioMech/FESolidSolver2.cpp`,
`FEElasticSolidDomain.cpp`, `FEElasticShellDomain.cpp`, `FELinearTrussDomain.cpp`,
`FEMassDamping.cpp`, `FEBodyForce.cpp`; `FECore/FEBodyLoad.cpp`. Where source and note disagree, the
source is right.

| Item | FEBio |
| --- | --- |
| Parameters | `rhoi`, `alpha`, `beta`, `gamma` on the solver; defaults -2, 1, 0.25, 0.5 |
| Rules (`FESolidSolver2::Init`) | `rhoi` -1: alpha_f = alpha_m = 1, beta 1/4, gamma 1/2. `rhoi` in [0, 1]: alpha_f = 1/(1 + rhoi), alpha_m = (2 - rhoi)/(1 + rhoi), beta = (1 + alpha_m - alpha_f)^2 / 4, gamma = 1/2 + alpha_m - alpha_f. Otherwise alpha_f = alpha_m = `alpha`, `beta` and `gamma` as given. A static step: alpha_f = alpha_m = 1 |
| Update (`UpdateKinematics`) | a = (x - x_n)/(beta dt^2) - v_n/(beta dt) + (1 - 1/(2 beta)) a_n; v = v_n + ((1 - gamma) a_n + gamma a) dt; the same for the shell displacement |
| Start of a step (`PrepStep`) | x kept; a and v from the formulas with x = x_n, in every analysis type ([steps.md](steps.md), section 13) |
| Inertia | Consistent mass with the reference density on alpha_m a + (1 - alpha_m) a_n (`InertialForces`); in the stiffness, the mass times alpha_m / (beta dt^2) |
| Mass (`MassMatrix`) | density times the sum over the element's own integration points of H_a H_b J0 w. tet4 has one point by default (`FE_TET4G1`, `FEBioXML/FEModelBuilder.cpp`): every entry is density V / 16, not the textbook V / 10 and V / 20; row sums and total agree |
| Initial accelerations (`InitAccelerations`) | A dynamic step at time exactly zero, if the loads there are not zero: M a = F, no internal force |
| `mass damping` | C v per unit mass, v the material point's velocity (`FEMassDamping::force`); stiffness C/dt per unit mass (`FEMassDamping::stiffness`) |
| Its sign per domain | K_b = -C/dt. `FEElasticSolidDomain::BodyForceStiffness` forms K_b (-H_a H_b rho J0) and `FELinearTrussDomain::BodyForceStiffness` subtracts K_b: +C/dt M. `FEElasticShellDomain::ElementBodyForceStiffness` adds K_b rho J0 M_a M_b: -C/dt M |
| Static step | `StiffnessMatrix` asks every active body load for its stiffness in any analysis type |
| `const`, `body force` | A constant f per unit mass, each component of `const` on its own curve. The domains add -rho f H_a to the residual (`FEElasticSolidDomain::BodyForce`, `FEElasticShellDomain::ElementBodyForce`, `FELinearTrussDomain::BodyForce`): the load acts along minus f. No stiffness; static steps too |
| Element set | `FEBodyLoad::SetDomainList` keeps the set's domain list; `FEBodyForce::LoadVector` and `StiffnessMatrix` loop over all elements of those domains. The set reaches only parameters given as a map over elements |

**FEBio develop.** Commit `95263fa` (Steve Maas, issue 70: the shell sign was not intended) makes
`FEMassDamping::stiffness` C gamma/(beta dt) with the solid's sign in the three shell domains. With
the alpha_f the solid and shell domains already put on it, that is the derivative;
`FELinearTrussDomain::BodyForceStiffness` still has no alpha_f, and a static step still adds the
stiffness, with that step's beta and gamma. Read at `e71ed38` and `a2a2bda`. The alpha_f the commit
adds is in the EAS and ANS shell domains, which this code does not have.

## 4. Design as built

| Piece | How |
| --- | --- |
| Time integration | `TimeIntegration.from_solver` by the rules above; `from_control` gives None for a static step; one per step (`System.step_time_integration`). `analysis/dynamics.py` |
| State | `u`, `v`, `a`, `a_mass` = alpha_m a + (1 - alpha_m) a_n; at alpha_f below 1 also `u_alpha`, `v_alpha` (`State`, `assembly/system.py`) |
| Kinematics | `update_kinematics`: one launch of `_kinematics` over every entry after each increment. Beam rotation entries: Newmark on the rotation increment in the material frame (`_rotation_kinematics`, FEBio's "beam kinematics") |
| Mass | `Term.mass_coefficients()`, one number per block, collected once by `System.set_dynamics`. Solids through `consistent_mass` (`elements/brick8.py`) with FEBio's rule; shells as the hex8 or penta6 they are run as; a solid through `warp.fem` sums element masses into its node-pair blocks (`FemSolidDomain.mass_coefficients`). Truss: rho A L / 3 and / 6 with the geometric length (`FELinearTrussDomain::ElementMassMatrix`), written from the area array at every update (`Term.write_mass`). Beams: translations through the blocks, rotary inertia by the domain. Springs and rigid parts: none |
| Inertia | `System._dynamic_residual`: minus the mass times `a_mass`; `System.tangent`: the mass times alpha_m / (beta dt^2) |
| Initial accelerations | `initial_state`: F from the non-internal terms, carried to rigid bodies, masked; if not zero, M a = F with `System.mass_matrix`. Rotation entries start at zero, as FEBio keeps only displacement accelerations; the rigid system takes its own |
| Mass damping | Not a term. `loads/mass_damping.py` lists each load; `System.set_dynamics` keeps a `DampingLoad`: C as a device array (`"<load>.C"`), the mass of its parts, a load curve as a factor set at each `System.update` and used in force and tangents. Force C M at `State.domain_v` |
| Constant body force | A term (`loads/body_force.py`): per entry, the row sum of the consistent mass, taken once (a truss's from its area at every update, `Term.add_lumped_mass`), times the vector and each component's curve value, in one launch. No stiffness |
| Element sets | `loads/body_load.py`: whole parts, as FEBio; a part list is a set of whole parts. The coverage report says so where a set holds part of a part. `elem_set` keeps FEBio's meaning; a load on some elements would be one value per element, not built |

A beam part under mass damping runs C M v on its translations, where FEBio 4.13.0 stops
([deviations.md](deviations.md), row 8n); a beam where alpha_m is not 1 takes its inertia as every
domain does, row 8s. The other differences are rows 15, 16, 17, 17a and 23
(where velocity and mass live; damping and body force through the mass; mass fixed at build except
trusses) and row 1 (the damping tangent).

## 5. What Warp provides

The block buffer and pattern map of the run path, through which mass and damping enter the tangent;
kernels over blocks (`_apply_scalar_blocks`, `_apply_damping`) and entries (`_kinematics`) that read
their inputs and add to or write their outputs once, so a tape passes through.

## 6. Tests

FEBio 4.13.0 at `e4df3f8` unless named; tolerances and counts live in the tests.

| Test | What it holds |
| --- | --- |
| `test_dynamics_units.py` | Rules; the update and the start of a step against FEBio's formulas; mass closed forms; a free body keeps its velocity |
| `test_dynamics.py` | `bk_mass_damping` (pressure on at time zero: initial accelerations) and `sh_lee_sacks_pressure` (36 Lee-Sacks shells); suite `dy16`, `dy07`; the damping tangents (D4); the exact tangent; a gradient through one step |
| `test_mass_damping.py` | A damped step in closed form for every damping tangent; coverage |
| `test_tet4_mass.py`, `test_tet4_dedicated.py` | tet4 mass, both routes; `bk_tet4_mass_damping` |
| `test_body_force.py` | `bk_body_force`, with reactions; a free body along minus f; gradients of the vector |
| `test_body_load_element_sets.py`, `test_part_lists.py` | `bk_element_set_loads`: half a part loads the whole part |
| `test_parameter_load_curves.py` | `bk_mass_damping_ramped`; the gradient with respect to C |
| `test_truss_damping_tangent.py` | `ch_truss_chords_damped_rhoi05` against FEBio develop: FEBio's counts with `"febio"`, fewer with the derivative |
| `test_febio_suite.py` | Suite `dy01`, `dy02`, `dy17`, `sh10`, `sh32`, `sh34`, `sh58` |
| `test_alpha_f.py`, `test_traction_and_pressure_maps.py` | Sections 12 and 13 |
| `test_initial_conditions.py`, `test_static_after_dynamic.py`, `test_rigid_dynamics.py` | [steps.md](steps.md), sections 13 and 14; [rigid_bodies.md](rigid_bodies.md) |

## 7. Decision points

| ID | Decision | Outcome | Why | Decides |
| --- | --- | --- | --- | --- |
| D1 | Mass: (a) consistent; (b) lumped | (a); (b) not built | FEBio's; (b) could serve a faster tier | Steve; Warp team for (b) |
| D2 | Velocity and acceleration: (a) in `State`; (b) on nodes | (a) | A step can be replayed for the adjoint | Steve, Warp team |
| D3 | Stress at an interpolated configuration | Built (section 12) | Suite `dy10`, `dy11`, `dy13`, `dy14` need it; the valve inputs, at `rhoi` 0, do not | Steve |
| D4 | Newton's stiffness for mass damping (`System.damping_tangent`) | `"febio"`, default and FEBio preset: C gamma/(beta dt), times alpha_f on solids and shells, not on trusses, and in a static step. `"exact"`, this code's preset: the derivative everywhere, nothing in a static step. `"febio-4.13"`: C/dt with the sign per domain. `"consistent"`: C/dt, one sign. The adjoint uses the derivative | A run takes FEBio's iterations and time steps; on damped trusses at alpha_f below 1 the derivative takes another path (`test_truss_damping_tangent.py`) | Steve, Jeff |
| D5 | Step sizes in the adjoint | Fixed | The controller is not differentiated | Warp team |

### FEBio with the corrected damping stiffness

FEBio at `e71ed38` takes the iterations of the derivative in every time step on solids and trusses
at alpha_f = 1, results to 2e-12; on shells the same iterates, with counts that differ where a
residual is at round-off beside `min_residual`
([finding](../../findings/2026-12-02_damping-stiffness-febio-develop.md)). `tests/test_dynamics.py`
holds the count on `bk_mass_damping` and the ratio of the three forms on the shell patch.

## 8. Verification

The FEBio test suite at `986005f` (`dy01`, `dy02`, `dy07`, `dy10`, `dy11`, `dy13`, `dy14`, `dy16`,
`dy17`, `ms01` to `ms05`, `sh10`, `sh32`, `sh34`, `sh58`), then generated inputs of
`references/small_problems` for what it lacks: mass damping on solids and shells (the suite has it on
trusses only), tet4, C on a curve, element sets, alpha_f below 1. Suite inputs with BFGS are compared
on the norm with full Newton and on counts with FEBio's strategy ([run_path.md](run_path.md)).
Of the suite's 44 dynamic problems in the solid module, 25 use the defaults, eight `rhoi` 1 and four
`rhoi` 0, all with rigid bodies. `sh_lee_sacks_pressure` with `dtol` 1e-10 in both codes agrees to
6e-13 (the stored reference stops at 1e-7). **Not covered:** a simple input at `rhoi` 0 (alpha_f 1, alpha_m 2), the valve inputs' setting; a
copy of `bk_mass_damping` with `rhoi` 0 would do.

## 9. Gradients

The reverse sweep, with the initial accelerations, is [sensitivity.md](sensitivity.md), section 5.

- `_kinematics` and `_interpolate` are kernels a tape passes: the dependence on the state before
  needs no code of its own.
- `System.tangent(exact=True)` has the mass with alpha_m / (beta dt^2) and the derivative of damping,
  alpha_f C gamma/(beta dt) M, whatever `damping_tangent` is.
- Parameters: `C` (a curve on it has no gradient); the body force vector; a truss's area through its
  mass and body force. Solid and shell mass is fixed at build: no gradient to density
  ([deviations.md](deviations.md), row 23). The initial velocity has none.
- FEBio has no adjoint; gradients are checked against central differences of this code.

## 10. Reserved

Lumped mass (D1); a body load on some elements of a part; a body force that varies in space.

## 11. Depends on

Numbering by (node, variable) and the `Term` contract of [run_path.md](run_path.md).

## 12. alpha_f below 1

With `rhoi` in (0, 1], or `alpha` below 1 with `rhoi` outside [0, 1] and not -1. `rhoi` 1 is the
midpoint rule: alpha_f = alpha_m = 1/2, beta 1/4, gamma 1/2.

### What FEBio does, term by term

Read at `e4df3f8` where `tp.alphaf` and each domain's `m_alphaf` are used. Anything not named is at
the end of the time step.

| Term | FEBio | Source |
| --- | --- | --- |
| Elastic solid | Nodes at alpha_f x + (1 - alpha_f) x_n, so F = alpha_f F_t + (1 - alpha_f) F_p; force from that configuration; material and geometric stiffness of it times alpha_f | `FEElasticSolidDomain::UpdateElementStress`, `ElementInternalForce`, `ElementGeometricalStiffness`, `ElementMaterialStiffness` |
| Elastic shell | The same on both faces, but the stiffness takes the shape gradients of the end of the step (`ContraBaseVectors(el, n, gcnt)` without alpha) | `FEElasticShellDomain::ElementStiffness`; `FESSIShellDomain::CoBaseVectors` |
| Three-field solid | Volume, U'(eJ) and point data at the intermediate configuration; alpha_f squared on the dilatational stiffness | `FE3FieldElasticSolidDomain::UpdateElementStress`, `ElementDilatationalStiffness` |
| Truss | Length and axis at the interpolated ends; stiffness times alpha_f | `FELinearTrussDomain::Update`, `ElementStiffness` |
| Mass damping | Force at alpha_f v + (1 - alpha_f) v_n; stiffness times alpha_f on solids and shells, not trusses | `FEMassDamping::force`; `BodyForceStiffness` |
| Surface and nodal loads, prescribed values, curves | End of the step: `FESurface::m_alpha` stays 1 in the solid module; `InitStep` uses the current time | `FECore/FESurface.cpp`, `FESolidSolver2::InitStep` |
| Springs, beams, contact | End of the step. The beam's inertia is on the end acceleration (`mp.m_dpt = mp.m_at * A_rho`), with no alpha_m | `FEElasticBeamDomain` |
| Constraints, rigid bodies | A Lagrange multiplier set interpolates its multiplier (`FELinearConstraintSet::LoadVector`); a rigid node's arm is interpolated (`FEResidualVector::Assemble`) | |
| alpha_f = 1/2 | With L = (F_t - F_p) F^-1 / dt, D = sym L: s += D ((W(F_t) - W_p)/(dt J) - s : D)/(D : D) if D : D exceeds machine epsilon, so the stress work is the change of strain energy. W_p is zero until a step at 1/2 has converged. Stiffness unchanged | `UpdateElementStress`; `PreSolveUpdate` (`m_Wp = m_Wt`) |
| alpha_f = 1/2, three-field | The same on the deviatoric part; pressure (U(eJt) - U(eJp))/(eJ (eJt - eJp)), none if eJt and eJp agree to machine epsilon. Its W_p holds U(eJt) where W is deviatoric only. Stiffness keeps U', U'' | `FE3FieldElasticSolidDomain::UpdateElementStress` |

So FEBio's Newton tangent is not the derivative in three places, all followed: the shell's shape
gradients, alpha_f squared, and the midpoint rule on the three-field solid. There FEBio's iteration
converges linearly, and three inputs set `max_refs` to 2000.

### What is built

- **Configuration and velocity:** `interpolate`, one kernel after each kinematic update, writes
  `State.u_alpha` and `State.v_alpha`; domains read `State.domain_u`, damping `State.domain_v`. At
  alpha_f = 1 nothing is formed.
- **Stiffness:** `State.alpha_f` scales the brick, three-field, tet4 and truss blocks; Newton gets
  FEBio's tangent, `linearize(exact=True)` the derivative. Damping by D4
  (`Term.body_force_stiffness_alpha_f` false on trusses).
- **Midpoint rule:** a kernel per material for the brick domain (`update_midpoint`) and the
  three-field point pass, from each material's `energy`; W_p from the displacement before when
  FEBio holds it (`State.energy_reference`).
- **History** is updated and committed at the interpolated configuration; outputs are those of the
  material points there, as FEBio's.
- **Refused:** alpha_f = 1/2 with history (FEBio's energy is a function of it,
  `FEViscoElasticMaterial::StrainEnergyDensity`) or through `warp.fem`; alpha_f below 1 with a rigid
  body with unknowns, an invariant beam, or a beam where alpha_m is not 1. The beam's case is its
  inertia, not alpha_f: `bm_spun_arm` agrees at `rhoi` 0.5 and differs at 1 and at 0, which runs
  (`beam_alpha_rows`, `analysis/steps.py`; [deviations.md](deviations.md), row 8s).

### Gradients

- **alpha_f other than 1/2:** the tape passes back the configuration, the damping velocity and the
  inertia (`sensitivity/over_steps.py`); history passes to the displacement before too. A State read
  from a file has no `u_alpha` and is refused.
- **alpha_f = 1/2:** none; the correction is in no tangent and `run_gradient` refuses. The tangent
  without it is about 1e-5 relative from the derivative on a neo-Hookean block: close, not right.
- **Forward sensitivities** are not built for alpha_f below 1.

### Tests

`tests/test_alpha_f.py`: the rules; suite `dy10`, `dy11`, `dy13`, `dy14`; eleven inputs of
`generate_alpha_f.py` (`SMALL`) on FEBio's counts and logs; exact tangents; alpha_f squared; the
midpoint gap; reverse sweeps; refusals; `bm_spun_arm` at `rhoi` 0.5 and 0.

## 13. A traction, and a pressure that varies over the surface

Read from FEBio develop at `a2a2bda` and compared with it.

| Load | FEBio | Load vector | Stiffness |
| --- | --- | --- | --- |
| `traction` | `FETractionLoad`: `scale` (default 1, takes the curve), `traction`, `shell_bottom`, `linear` | sum_n w_n H_a (scale lc) t \|dx/dr x dx/ds\|, current facet or reference with `linear` 1; reversed on the back face | None, also with `linear` 0 (a TODO in the source) |
| `pressure`, map | `FEMappedValue` on a `SurfaceData`: `FESurfaceMap` in `FMT_MULT`, a row of one value filling its facet (`FEBioMeshDataSection4::ParseSurfaceData`); sum_j H_j v_j (`FESurfaceMap::value`) | The pressure with p the point value times the curve | As the pressure |
| `pressure`, math | `type="math"` or a non-numeric text: `FEMathValue` of X, Y, Z (`m_r0`) and t | The same | The same |

**Built.** `loads/traction.py`: zero Newton blocks, as FEBio; the exact tangent through the area.
`loads/pressure.py` takes a value per integration point (`values`), from a number, a math expression
evaluated on the host (`model/math_expression.py`), or a map interpolated in the kernel; the scale is
then 1. **Refused:** a traction as a map or math or with a curve on `traction`; a map on another
surface, of `FMT_NODE`, from a generator, or with mixed rows; math names other than X, Y, Z, t.
**Gradients:** `traction`, `scale`, a map's `"<load>.values"`; none for math.
**Tests:** `tests/test_traction_and_pressure_maps.py`, eight inputs against FEBio develop with its
iterations per time step; suite `ma14`, `mi36`.
