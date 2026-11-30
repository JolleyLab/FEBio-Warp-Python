# Sensitivity over steps

First template for discussion, November 28, 2026 (v0.3). Nothing here is settled. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**What changed from v0.2.** That version was design only. The reverse sweep over the steps of a dynamic run is now built as a first template (`sensitivity/over_steps.py`) and checked against central differences, also through the closure of the open mitral input. What was built and measured is in section 5 under "The reverse sweep, as built". The design of the other sections is as it was. Also built since v0.2, and recorded where they belong: gradients of chord tension and of the chord force on a node set ([trusses_and_springs.md](trusses_and_springs.md)); contact in the adjoint with the smooth contact tier, and smooth measures of contact for objectives ([contact_in_run.md](contact_in_run.md), pieces 6 and 7).

**Scope.** How the adjoint of the run path, which differentiates one equilibrium solve, extends to a dynamic run of many steps with history and contact, and which decisions the team needs to make for that to work.

**Why this note carries more decisions than the others.** FEBio has no adjoint: no derivative of a solution with respect to a parameter through the solve. It does have forward-mode automatic differentiation by dual numbers (`FECore/ad.h`, `ad2.h`), used locally, for example to obtain the stress and tangent of `neo-Hookean AD` and `Mooney-Rivlin AD` from a strain energy. Its route to parameter identification is its optimization module, which calls the forward model repeatedly (the suite's eleven `op` problems use Levenberg-Marquardt). So for every other area there is a FEBio design to follow, and for gradients of a solution there is not. The choices below are FEBio-Warp's own and are the ones where input from the Warp team and from Steve and Jeff matters most.

## 1. Summary

- **What exists.** A gradient through one converged static state, with respect to every parameter any term exposes, at the cost of one transpose solve; and, since v0.3, through the steps of a dynamic run by a reverse sweep (section 5). The solve can sit on a `wp.Tape` as one step. Checked against a closed form and finite differences on the pressure case.
- **What both applications need.** A gradient through a dynamic run: 200 steps for the mitral input, more than 200 for TPVR.
- **The extension is a reverse sweep over the stored States**, one transpose solve per step, with the tape giving the dependence of each step on the one before.
- **The transpose solve is likely the main added cost of a gradient.** With an iterative solver it is a second Krylov solve. With a direct solver that can solve with the transpose from existing factors, as cuDSS is documented to, it would be two substitutions where Newton's tangent is the exact one ([linear_solve.md](linear_solve.md), section 4 and decision L5).
- **Every term must be able to give its exact tangent.** Section 4 lists the known places where FEBio's Newton tangent is not the derivative of the residual: three when this was written, six now.
- **Memory is modest for the first targets** if only converged States are stored.

## 2. Forward run and reverse sweep

```mermaid
flowchart TB
    subgraph fwd["Forward: Newton iterations are not recorded"]
        direction TB
        s0(["State 0"]) --> st1["step 1"] --> s1(["State 1"]) --> stn["steps 2 to N"] --> sn(["State N"])
    end
    sn --> J["Output J"]

    subgraph rev["Reverse: one transpose solve per step"]
        direction TB
        an["adjoint N<br/>K_N^T lambda_N = dJ/du_N"] --> an1["adjoint N-1<br/>adds the dependence of<br/>step N on State N-1"] --> a0["... down to adjoint 1"]
    end
    J --> an
    an -.-> g["dJ/dp<br/>summed over steps"]
    an1 -.-> g
    a0 -.-> g
```

For step n with residual R_n(u_n; s_{n-1}, p) = 0, where s holds u, v, a and committed history:

- solve K_n^T lambda_n = (the derivative of J with respect to u_n, plus what later steps passed back);
- run the tape backward over `update` and `residual` of step n to get lambda_n times the derivatives with respect to p and to s_{n-1};
- add the first to dJ/dp and pass the second to step n-1.

The kernels are the forward ones. `linearize` is never taped.

## 3. What each area must supply

| Area | For the reverse sweep | State |
| --- | --- | --- |
| Run path | `linearize(exact=True)`; `parameters()` per term; the solve as one taped step | In the template |
| Dynamics | The update of v and a as a kernel, so the tape gives its derivatives; the mass term in the exact tangent | [dynamics.md](dynamics.md) |
| Materials with history | Trial and committed history kept apart, so a step can be revisited | In the material layer for uniaxial models; `commit` and `rollback` are called and do nothing in the run path |
| Contact | Pairs frozen at each converged State and stored with it | Built: done at every converged state of a run (section 5) |
| Time step controller | Step sizes treated as fixed in the reverse sweep | The run path note states this |
| Springs, pressure, mass damping, boundary values | Their parameters as device arrays | Pressure, spring and truss parameters exist, as do the `C` of a mass damping load, the vector of a constant body force, the scale of a nodal load, `kc` of a contact potential and the penalties of a `sliding-elastic` interface and a `slide-line` constraint. The mass carries no gradient yet; boundary values are proposed in the constraints note, and the values of a rigid motion the input prescribes are not parameters either ([constraints.md](constraints.md), section 6: gradients with respect to material parameters are checked with such a body in the model) |

## 4. Tangents that are not derivatives

Newton only needs a direction, so FEBio is free to use an approximate tangent. The adjoint formula holds only for the true derivative. Known cases in the features the applications use:

| Feature | FEBio's Newton tangent | Exact tangent | Source |
| --- | --- | --- | --- |
| `pressure` with `symmetric_stiffness` 1 | Symmetrized form | The full follower-load derivative | Run path note, measured |
| `tangent_scale` on `isotropic Lee-Sacks` | `c0` multiplied by the scale in the tangent only | The unscaled tangent | Integration note |
| `mass damping` | C/dt | C gamma/(beta dt) | `FEMassDamping::stiffness`; found while writing [dynamics.md](dynamics.md) |
| `contact potential` | The pair Hessian with weights of the current configuration that are not differentiated | With reference weights (the smooth form) the tangent is the second derivative of an energy; with FEBio's weights the tangent is off from the derivative of the force by 25 percent on the fold case | [contact_in_run.md](contact_in_run.md), decision K7 |
| `slide-line` | `eps w (I - t t^T)`, the derivative only inside a segment of a fixed line with no multiplier | The second derivative of the constraint energy | [shape_enforcement.md](shape_enforcement.md), decision F1 |
| `sliding-elastic` | FEBio's slip-branch stiffness, not transcribed here | The derivative of FEBio's force with the facet held, not symmetric | [shape_enforcement.md](shape_enforcement.md), decision F2 |

Point 4 of the run path note asks Steve and Jeff whether there are others. The third row is one answer found in the source, and the last three were found while those features were built (for `sliding-elastic` the two were not compared entry by entry; the iteration counts differ). One case found to be exact: the stiffness of FEBio's `linear-truss` domain is the derivative of its force ([trusses_and_springs.md](trusses_and_springs.md)). Not yet checked: the three-field solid.

## 5. Initial explorations

| Explored | Result | Where |
| --- | --- | --- |
| Adjoint through one static equilibrium, for every parameter of every term | Matches a closed form to 2e-9 and central differences | Run path note, `sensitivity/adjoint.py` |
| The solve as one step on a `wp.Tape`, between other Warp kernels | Gradient with respect to an upstream variable to 1e-6 or better | Run path note |
| The adjoint with FEBio's symmetrized pressure tangent in place of the exact one | Wrong sign: 0.0020 against -0.0350 | Run path note |
| The reverse pass through `warp.fem` integrands | Passes the gradient check | Run path note |
| Gradients of the contact potential with pairs frozen | Tested | Contact draft |
| Gradients of material stress with respect to parameters | Tested | Materials draft |
| A gradient through the steps of a dynamic run, also with contact | Built and checked; below | `sensitivity/over_steps.py` |
| A gradient through material history | Not explored | |

### The reverse sweep, as built

`run_gradient(system, states, dJ_du)` takes every converged State of a dynamic run and the derivative of an output with respect to the displacements of the states it reads, and returns the derivative with respect to every parameter array of the system. Per step, from the last to the first: one solve with the transpose of the exact tangent of the step (mass, damping and the contact tangent at the pairs of the converged state included), and one reverse pass of a `wp.Tape` over the forward kernels of the step (the kinematics update, every term's `update` and `residual`, the inertial and damping forces), seeded with the adjoint solution at the residual and with the accumulated sensitivities at the velocity and the acceleration. That pass gives the parameter derivative of the step and what is handed to the step before. A run that starts with FEBio's initial accelerations (a load at time zero) ends the sweep with one solve with the mass matrix. Step sizes and contact pairs are those of the forward run (decision S3).

Against central differences of the whole run, with respect to every parameter; cases with fixed time steps, converged to `dtol` 1e-11:

| Case | Steps | Output | Largest relative difference |
| --- | --- | --- | --- |
| `sh_lee_sacks_pressure`: quad4 shells under pressure, from rest | 6 | A displacement at the end | 5e-10 (four material parameters, the pressure) |
| The same | 6 | A displacement at step 3 plus the same at the end | below 1e-6 (the pressure) |
| `bk_mass_damping`: a hex8 block, mass damping, a load at time zero | 5 | A displacement at the end | 2e-8 |
| `sh_self_contact_fold` run as a dynamic series, smooth contact tier; contact starts on the way | 30 | A displacement at the end | 3e-8 |
| The same | 30 | The soft contact area at the end | 2e-9 |

Through the closure of the open mitral input (smooth contact tier; 248 steps; a Quadro RTX 8000 with the `cudss` solve). The output is the soft contact area at the end of the run with a traction scale of a tenth of the pressure, 66.26:

| Measured | Result |
| --- | --- |
| The forward run, as the input asks (`dtol` 1e-3) | 126 s when this was first measured; 74 s since the contact changes of [linear_solve.md](linear_solve.md), section 6 |
| The reverse sweep over its 248 steps, for all 161 parameters at once (4 of the leaflet material, 100 chord rest lengths, 7 per chord set of 8 for the spring curves, the pressure) | 46 s; 34 s since |
| The gradient from the states of that run against the gradient from the same steps converged to `dtol` 1e-9 | Within 2e-4 for every parameter set (relative, in the norm); 1.3e-3 for the pressure. FEBio's tolerance for this input is loose for an adjoint, and costs little here |
| Central differences of whole runs replayed on the same steps at `dtol` 1e-9, relative step 1e-3: the leaflet parameter `c2` | Agrees to 6e-4 |
| The same for one chord rest length | Agrees to 4e-3; to 7e-4 with a relative step of 1e-4 and to 2e-5 with 1e-5 |
| The same for one point of a chord's force curve | Off by 2.8 percent; by 0.16 percent with a relative step of 1e-4. The chord law of this input has a corner at the slack length; see below |

Three readings of this.

- **The sweep costs a third to a half of the forward run** on this model, and the cost does not grow with the number of parameters. Central differences for the same 161 parameters would take 322 runs.
- **The numbers mean something.** The largest sensitivities of the soft contact area are to the leaflet's `c2` (-175 per unit) and, among the chords, to rest lengths of the sets A1 (-6.4 area units per unit of length for the most sensitive chord), P1 (-3.6) and P2_1 (-2.3). Lengthening those chords loses coaptation area, as one would expect of a prolapse model. No clinical conclusion is drawn from one model.
- **The chord law has a corner, and the check feels it.** The chords of this input are FEBio `nonlinear spring`s with a piecewise-linear force: zero up to an elongation of 4, then a straight line. The sweep uses the slope on the side each chord is on at each converged state (decision S3); a central difference with a finite step carries chords across the corner. `smooth tension-only linear spring` (decision C9 of [trusses_and_springs.md](trusses_and_springs.md)) exists for this reason. With a step ten times smaller the differences shrink by factors of 6 and 17, and for the rest length by another 30 with a step ten times smaller again (to 2e-5), as they should if the sweep is right and the difference quotient is what the corner disturbs.

For trusses, which law and which parameter is checked through a solve and through dynamic steps is stated in one table: [trusses_and_springs.md](trusses_and_springs.md), section 13, "Extent of the gradients".

Limits of the template: the mass of solids and shells carries no gradient (a density is not a parameter; the mass of a truss, and a constant body force on it, follow its area and pass a gradient to it, since November 29; the `C` of a mass damping load, `kc` of a contact potential and the vector of a constant body force are parameters with gradients); materials with history are not covered; a static step after a dynamic one is not covered (the reverse sweep does cross the other boundaries between analysis steps, [steps.md](steps.md)); the transpose solve repeats the analysis of the matrix at every step, where the transpose solve mode of cuDSS on the factors of a Newton iteration would not ([linear_solve.md](linear_solve.md), decision L5).

## 6. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| S1 | How a run is differentiated | (a) Adjoint per converged step, with the tape used only for one residual evaluation. (b) Tape the whole run including Newton iterations | (a). Memory and cost do not grow with the number of Newton iterations, and the result does not depend on how the solve converged | Warp team |
| S2 | The exact-tangent contract | Every term must be able to return the true derivative of its residual, apart from the tangent Newton uses | Keep `linearize(exact=True)` as part of the `Term` contract, with a finite-difference test per term | Steve, Jeff |
| S3 | Choices that are not differentiable | Contact pairs and gates, the slack corner of a spring, step sizes, line search and quasi-Newton history | Hold each fixed at its converged value. The gradient is then that of the path actually taken. State this in the documentation of every gradient | Warp team, Steve |
| S4 | Which parameters are differentiable | (a) Only material parameters. (b) Every parameter a term holds as a device array | (b): material, pressure, `kc`, spring curve, truss area, modulus and rest length, prescribed values. Node coordinates later. Built as (b) for all of these but the prescribed values; still open | MJ, team |
| S5 | Parameter names | A registry from FEBio's names (`fem.material('Valve').c0`, as FEBio's optimization module writes them) to device arrays | Use FEBio's naming so an optimization input can name the same parameters | Steve |
| S6 | Checking a gradient when FEBio has none | (a) Finite differences of FEBio-Warp itself. (b) Closed forms on single elements. (c) Central differences of two FEBio runs with a perturbed input, on a suite problem. (d) Recovering the parameter of a suite `op` problem | (a) and (b) in the unit tests for every term. (c) once per area as an independent check. (d) as an outcome-level check | Steve, Warp team |
| S7 | Storage for the reverse sweep | (a) Keep every converged State. (b) Checkpoint and recompute | (a) for the first targets (estimate below) | Warp team |
| S8 | Precision | (a) Double for forward and reverse. (b) Single for the reverse pass | (a) | Warp team |
| S9 | The port for other tools | The adjoint solution is the sensitivity to a nodal force. A nodal-force term gives Newton, the physics library, forces in and positions out with gradients | Build the nodal-force term early. The suite's truss and spring problems need it for their loads in any case. The term is built (`loads/nodal_load.py`, one differentiable value per node); the wrapper with Newton's `step` signature is not | Warp and Newton teams |
| S10 | Tangents from automatic differentiation | (a) Hand-written tangents transcribed from FEBio. (b) Tangents derived from the residual or energy by Warp's differentiation, as FEBio does with dual numbers for two materials | (a) for Newton, so iteration counts match FEBio. (b) as the standing check that a tangent is exact, and as a candidate for new terms. A material-layer question as much as one for this note | Steve, Jeff, Warp team |

On S6 (c): FEBio's convergence tolerances limit how accurate a difference of two FEBio runs can be, so the inputs would be run with tight tolerances and a step in the parameter chosen well above the solver noise. On S6 (d): the suite pairs eleven models (`oi01` to `oi11`) with optimization inputs (`op01` to `op11`). Four fit a neo-Hookean parameter on small solid models (`op06`, `op08`, `op10`, `op11`). Running FEBio's side needs a build with the Levenberg-Marquardt library, which the source build used so far does not have.

## 7. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| Storage | Keep every converged State on the device (u, v, a, history, contact pairs) | The reverse sweep needs each one. See the estimate below |
| Entry points | `parameter_gradient` and `solve_on_tape` extended from one step to a run, with the same signatures. As built: a separate `run_gradient(system, states, dJ_du)` in `sensitivity/over_steps.py` | Code that uses a static gradient today keeps working |
| Outputs | J may read any stored State, not only the last | Closure is judged over the cycle; a device's final shape is one state |
| Checks | `check_parameter_gradients` on a dynamic single element over three steps, for every parameter | The standing gradient case, extended. It runs in the unit tests |
| Checkpointing | Not now | Only needed when stored States no longer fit |

Storage estimate, converged States only, double precision, without history or pairs:

| | Entries | Per State (u, v, a) | States | Total |
| --- | --- | --- | --- | --- |
| Mitral closure | Up to 14,884 | About 1.1 MB | 200 | About 0.2 GB |
| TPVR (file 3599) | At least 65,011 | About 4.7 MB | 220 at the nominal step sizes | About 1 GB |

## 8. Design variables the applications point to

Listed to show which parameters must be device arrays. Built since: chord rest lengths and force curves, leaflet material parameters and the pressure, differentiated through the closure of the open mitral input (section 5). The others are not.

| Application | Variable | Where it lives |
| --- | --- | --- |
| Valve | Chord cross-sectional area, modulus and rest length (truss chordae) | Per-element arrays of the truss domain ([trusses_and_springs.md](trusses_and_springs.md)) |
| Valve | Chord slack length and stiffness (spring chordae) | Spring curve points and `scale` ([trusses_and_springs.md](trusses_and_springs.md)) |
| Valve | Leaflet material parameters | Material parameter arrays (pull request 2) |
| Valve | Pressure | The pressure array of the run path |
| Device | Vessel wall parameters, which are often unknown for a patient | Material parameter arrays |
| Device | Crimp depth | `scale` of `normal displacement` ([constraints.md](constraints.md)) |

## 9. Reserved

- **Gradients through a change of contact pairs.** The pair list is piecewise constant in the positions.
- **Shape gradients.** Derivatives with respect to node coordinates.
- **Gradients with respect to step sizes** chosen by the time step controller.
- **Single-precision reverse passes.**

## 10. Depends on

State apart from the model, and one implementation of each term for forward and reverse (run path, sections 4 and 7).
