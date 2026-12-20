# Sensitivity over steps

First template for discussion, December 2026 (v0.5). Nothing here is settled.

**Also new in v0.5.** Gradients of a whole TPVR device run, checked against differences of runs (section 15). A fit with the Jacobian: Levenberg-Marquardt steps with the forward sweep's Jacobian, on a small patch and on the closure of the open mitral input (section 13).

**What changed from v0.4** (December 2026, v0.5). The grouping that lets parameter directions share residual evaluations (section 11) is now a tool of its own, `assembly/coloring.py`, and has a second use: the tangent of a whole model against the derivative of its residual, in a number of evaluations that does not grow with the model. It is section 12, with decision points G1 to G5.

**What changed from v0.3.** A forward (tangent) sweep is built beside the reverse one: the derivative of every displacement with respect to a set of parameter directions, with the right-hand sides of all directions solved together (`sensitivity/forward.py`). It is section 11, with its equations, what was measured and its decision points F1 to F7. Terms may now state which entries a parameter acts on (`Term.parameter_entries`), which lets directions share residual evaluations. Nothing in the other sections changed but the pointers to it.

**What changed from v0.2.** That version was design only. The reverse sweep over the steps of a dynamic run is now built as a first template (`sensitivity/over_steps.py`) and checked against central differences, also through the closure of the open mitral input. What was built and measured is in section 5 under "The reverse sweep, as built". The design of the other sections is as it was. Also built since v0.2, and recorded where they belong: gradients of chord tension and of the chord force on a node set ([trusses_and_springs.md](trusses_and_springs.md)); contact in the adjoint with the smooth contact tier, and smooth measures of contact for objectives ([contact_in_run.md](contact_in_run.md), pieces 6 and 7).

**Scope.** How the adjoint of the run path, which differentiates one equilibrium solve, extends to a dynamic run of many steps with history and contact, and which decisions the team needs to make for that to work.

**Why this note carries more decisions than the others.** FEBio has no adjoint: no derivative of a solution with respect to a parameter through the solve. It does have forward-mode automatic differentiation by dual numbers (`FECore/ad.h`, `ad2.h`), used locally, for example to obtain the stress and tangent of `neo-Hookean AD` and `Mooney-Rivlin AD` from a strain energy. Its route to parameter identification is its optimization module, which calls the forward model repeatedly (the suite's eleven `op` problems use Levenberg-Marquardt). So for every other area there is a FEBio design to follow, and for gradients of a solution there is not. The choices below are FEBio-Warp's own and are the ones where input from the Warp team and from Steve and Jeff matters most.

## 1. Summary

- **What exists.** A gradient through one converged static state, with respect to every parameter any term exposes, at the cost of one transpose solve; and, since v0.3, through the steps of a dynamic run by a reverse sweep (section 5). The solve can sit on a `wp.Tape` as one step. Checked against a closed form and finite differences on the pressure case.
- **What both applications need.** A gradient through a dynamic run: 200 steps for the mitral input, more than 200 for TPVR.
- **The extension is a reverse sweep over the stored States**, one transpose solve per step, with the tape giving the dependence of each step on the one before.
- **The transpose solve is likely the main added cost of a gradient.** With an iterative solver it is a second Krylov solve. With cuDSS it is a factorization of the transposed exact tangent and a solve. cuDSS's solve with the transpose on the factors of the tangent was built and measured on a branch at `f2aafcd`: the same gradients, no gain on the current workloads, not merged ([record](../../findings/2026-12-20_cudss-transpose-adjoint.md)): Newton's own factors are of the last iterate, not of the converged state, so each state still has a factorization of its own.
- **Every term must be able to give its exact tangent.** Section 4 lists the known places where FEBio's Newton tangent is not the derivative of the residual: three when this was written, six now.
- **Memory is modest for the first targets** if only converged States are stored.
- **For many outputs and few parameters there is a forward sweep** (section 11): one factorization per state and one substitution per parameter direction, all directions in one call of the solver. It gives the Jacobian of the displacements, which a Gauss-Newton or Levenberg-Marquardt fit needs and one adjoint does not give.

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
| Materials with history | Trial and committed history kept apart, so a step can be revisited | In the material layer for uniaxial models. For solid models since December 2, 2026: committed and trial history at the integration points of the brick domain, committed when a time step converges, with each converged State holding the history it started from and ended with ([materials.md](materials.md), "History at the integration points"). The reverse sweep carries the adjoint of the history since December 2, 2026 (section 7, "Through material history"); the forward sweep carries it too (section 11); the adjoint and the forward sensitivity of one state refuse such a part |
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
| `edge-to-surface sliding contact` | The penalty stiffness at weights W held (half the lengths of the segments at each edge node), symmetric | Plus the change of W with the segment lengths, not symmetric; FEBio's is 0.36 (relative) from the derivative of the force on E1 | [contact.md](contact.md), "Gradients (stage E-G)" |

Point 4 of the run path note asks Steve and Jeff whether there are others. The third row is one answer found in the source, and the last four were found while those features were built (for `sliding-elastic` the two were not compared entry by entry; the iteration counts differ). One case found to be exact: the stiffness of FEBio's `linear-truss` domain is the derivative of its force ([trusses_and_springs.md](trusses_and_springs.md)). Not yet checked: the three-field solid.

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
| Forward sensitivities: every displacement with respect to a set of parameter directions, static and through dynamic steps | Built and checked against the adjoint and against differences of runs; section 11 | `sensitivity/forward.py` |
| A gradient through material history | Built and checked against differences of runs, static and dynamic, on FEBio's `viscoelastic`; section 7 | `sensitivity/over_steps.py`, `tests/test_history_adjoint.py` |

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

Limits of the template: the mass of solids and shells carries no gradient (a density is not a parameter; the mass of a truss, and a constant body force on it, follow its area and pass a gradient to it, since November 29; the `C` of a mass damping load, `kc` of a contact potential and the vector of a constant body force are parameters with gradients); a static step after a dynamic one runs since December 2, 2026; the sweep follows it since December 6, 2026 (its states are solved as static, and what the dynamic step after it reads of their velocity and acceleration, FEBio's predictor of those of the state before, goes back through the transpose of that linear map; against differences of whole runs on `ch_truss_dynamic_static_dynamic` without its damping, `tests/test_static_after_dynamic.py`, `Gradients`, 1e-6; without the transpose 220 percent off), and refuses it only where a mass damping load acts in the static step, whose residual reads a velocity that earlier states set ([steps.md](steps.md), section 13; the reverse sweep does cross the other boundaries between analysis steps); the transpose solve repeats the analysis of the matrix at every step, where the transpose solve mode of cuDSS on the factors of a Newton iteration would not ([linear_solve.md](linear_solve.md), decision L5).

**Through material history (December 2, 2026).** A part whose material has history at its integration points ([materials.md](materials.md), "History at the integration points") adds a second unknown to every step, static or dynamic: the history q_n the step ends with, q_n = Q_n(u_n; q_{n-1}, p), while its residual reads q_{n-1}. `run_gradient` carries q_bar, the sensitivity of the output to the history in hand, beside those of u, v and a ([nitinol.md](nitinol.md), section 5; Michaleris, Tortorelli and Vidal 1994, [doi:10.1002/nme.1620371408](https://doi.org/10.1002/nme.1620371408)):

    g_n          = (as before) + (dQ_n/du_n)^T q_bar_n
    K_n^T lam_n  = g_n
    dJ/dp       += lam_n . dR_n/dp + q_bar_n . dQ_n/dp
    q_bar_{n-1}  = dJ/dq_{n-1} + (dR_n/dq_{n-1})^T lam_n + (dQ_n/dq_{n-1})^T q_bar_n

- **In Warp.** The tape of the step (kinematics, `update`, residual) is run backward twice: first seeded with q_bar_n at the trial history the update wrote, then, after the transpose solve, with lam_n at the residual. Both passes replay one recorded tape; the gradients are read and the tape zeroed between them. q_bar is read from the gradient of the array the State's time step started from, which is the array the State before ended with. Per step: the one transpose solve as before, and a second reverse pass only while q_bar is not zero.
- **Static steps.** A static step no longer ends the sweep: nothing of u, v, a passes back from it, and q_bar does. `run_gradient` therefore also serves a run with no dynamic step when a material has history, where `parameter_gradient` at the last state would hold the history fixed and is refused.
- **Outputs.** Of the displacements of any stored states, as before, and of the history a state ended with (`dJ_dq`).
- **Evidence** (`tests/test_history_adjoint.py`; no FEBio counterpart, so consistency only): on a block of 12 hex8 of FEBio's `viscoelastic`, 12 time steps, an output of two states. Every material parameter (g0, coefficients, relaxation times, E, v) and every nodal force against central differences of the whole run to 1e-6 of the largest entry: static and driven by displacements, static and driven by forces, and dynamic. An output of the final history the same way. The run with two cut time steps and converged steps of several sizes (`ve_block_creep_cut`) the same way. With the history lines left out, the gradients of the relaxation times are wrong by more than a tenth of their size. CPU and GPU.
- **The forward sweep** carries the history as well since December 2, 2026: K_n du_n = dR_n/dp dp + dR_n/dq_{n-1} dq_{n-1} and dq_n = dQ_n/du_n du_n + dQ_n/dq_{n-1} dq_{n-1} + dQ_n/dp dp, both right-hand sides as differences along the direction (the residual at p + eps dp, q_{n-1} + eps dq_{n-1}; after the solve the update at those and u_n + eps du_n), as dR/dp dp is formed. The moved history is given to a copy of the State. Its columns contracted with the weights of an output agree with the reverse sweep to 1e-7, and a column with a difference of runs to 1e-6, static, dynamic and through cut time steps (`tests/test_history_adjoint.py`). First version: dq is kept on the host, and with a part with history the directions are differenced one at a time over the whole residual (`share` and `local` are not used). **Not across a switch of a law:** where a point sits on a switch (a superelastic point holding still on a plateau) the partial derivatives differ on the two sides, the two-sided difference is the mean of two branches and the column would be wrong. Each difference is checked against the value at the state (and, where it looks like a kink, at twice the step, which tells a kink from a curvature), and `run_sensitivity` refuses with a pointer to the reverse sweep, which replays one branch and is right there. Found with the superelastic truss (`tests/test_truss_history.py`).
- **Not across a restart** (December 18, 2026; R12 of [restart.md](restart.md), section 13). With a part with history, `run_sensitivity` refuses States that span a restart or came from a file, by the check of the reverse sweep (`_check_history_passes` of `over_steps.py`, D9 of Handoff BG, shared and named by the sweep that calls it): a continued run starts from history restored by value, and a State read from a file holds none, so the sweep would go on from them as from virgin material. Before the refusal a list with a State from a file returned, without a word, a column 15 % off (or, starting at that State, about 100 % off) on `ve_block_relax`, and a list across a restart in memory raised that a State was left out. It raises `NotImplementedError` naming the term and saying to run the model again from its start with `keep_states=True` (`tests/test_history_adjoint.py`, `ForwardAcrossARestart`). A run with no restart gives the same columns to the last bit on the CPU.
- **Not built.** In `output_jacobian`, the part of an output that reads the stress or the history of a part with history through the history its state started from (outputs of displacements are complete). The cheaper route for a monotonic release (the adjoint of one state from a chosen committed history, nitinol note 5.6). The initial history as a parameter. Storage is every history array of the run, kept by the States; no checkpointing.

**alpha_f below 1 (December 2, 2026).** With `rhoi` above 0 the residual of a step reads the state before it also through the configuration of the domains, alpha_f x + (1 - alpha_f) x_n, and through the velocity of the damping. Both are formed by one kernel on the tape of the step, so the reverse sweep passes them back with no other change, and the exact tangent has alpha_f on the stiffness of those domains. Checked against central differences of the run at alpha_f = 2/3, through five time steps: a hex8 with a pressure at time zero and mass damping, the three-field solid, a block on trusses and the shell patch, to 1e-6 relative (`tests/test_alpha_f.py`). Not covered, and refused with the reason: alpha_f = 1/2, the midpoint rule, where FEBio corrects the stress to conserve the strain energy and no tangent has the derivative of the correction (the tangent without it is 1e-5 relative from the derivative on a neo-Hookean block, so a gradient through it would be near and not right); and the forward sensitivities of section 11, whose columns do not carry the two new dependences. [dynamics.md](dynamics.md), section 12.

**Anchors held (December 2, 2026; Handoff K, K3-4).** The adjoint no longer refuses a tied or sticky interface. The anchors of `contact/anchored.py` (per point the facet it is held to and where on it) are history; a State that a run keeps carries them in its restart record, and the adjoint gives them back to the term before it linearizes at that State (`sensitivity/adjoint.py`, `hold_history`, by the call a restart uses), and again after the term's update, which for a sticky interface would otherwise test for attachment and release anew. The reverse sweep over steps does the same for each State. The term's own flag stays False, and a State without its record is refused as before. What the gradient is:

| Case | Check | Result |
| --- | --- | --- |
| `ti_blocks`: two hex8 blocks tied, static | Adjoint at the last State against central differences of the equilibrium solved again from that State (`check_equilibrium_gradients`), and against central differences of the whole run | Both within 1e-8, for the two materials and the penalty. A tied anchor is placed in the undeformed mesh and does not move with a parameter, so the gradient is the derivative of the run |
| `st_grasp_quad4`: a shell leaflet grasped by a sticky interface, 20 static time steps, 16 nodes attached in time step 8 and 4 more in 17; at the end, three time steps after the last event | The same two | Against the equilibrium with the 20 anchors held: 1e-8. Against the whole run: 2e-5 to 6e-5 relative. The run places each anchor where the node met the surface, which moves with the parameter, and the gradient with the anchors held has no such part. It is the derivative of the model with the grasp as found, not of the run |

For sticky contact there is a second reason the gradient is not the derivative of the run, which no check here measures: the anchor is chosen in the update after an iterate ([deviations.md](deviations.md), row 8e), so the forward result depends on the path of the Newton iteration. At an event (a node about to attach or release within the step of a difference) neither kind of difference means anything; the checks are made away from one. Not built: the projection on the tape at the step of the event, which would give the missing part for a tied anchor placed in a deformed state; the forward sensitivities, which still refuse these terms. Refused: a tied interface with `offset_shells`, whose stiffness, FEBio's, leaves out the turning of the facet normal and so is not the derivative of its force; and the other terms with anchors (`sliding-elastic` between two deformable bodies, `tied-elastic`), which are not of the kind held here. `tests/test_gradients_through_anchors.py`.

**Edge-to-surface sliding contact held (December 6, 2026; Handoff AE, E-G).** FEBio's `edge-to-surface sliding contact` is held the same way: a kept State's record holds the facet and (r, s) of each edge node, and the adjoint gives them back (`HISTORY_HELD`), with the exact tangent of section 4. Against differences on E1 (tri3) and E2 (warped quad4) with one wire node free: 2e-6 of the equilibrium, 2e-5 of the run, and the same for the `scale` of a `normal displacement` that moves the facet, which needs the term's own reverse step on the tape (its force kernel reads work arrays the tape does not follow to u); differences of the equilibrium on a quad4 are 1e-3 off by FEBio's projection tolerance, not by the gradient ([contact.md](contact.md), "Gradients (stage E-G)"). Forward sensitivities refuse it.

**Conditions with `relative` declared in a later step (December 6, 2026).** A `prescribed displacement` or `normal displacement` with `relative` 1 declared in analysis step s holds its components at o + f(t), where the offset o is their displacement at the state step s starts from ([constraints.md](constraints.md), section 4). Every state of step s reads that state through o. `run_gradient` sums over the states of the step dJ/du_n at the condition's components (the direct part and what the adjoint and the reverse passes give them, as for a parameter of a condition) and, when it reaches the start state, adds the sum to the sensitivity of that state's displacement there. A static run with such a condition is one the sweep is for; the adjoint of one state refuses it and points to the sweep. Against central differences of whole runs, every parameter (`tests/test_relative_gradient.py`): a two-step hex8 block and the tube of `bk_normal_displacement_tube` (where the offset reaches the `scale` of the first step's condition), held to 1e-7 of the largest entry of each array (measured 1e-10 to 5e-9), and a beam segment on a tri3 facet moved on by such conditions, our beam with the smooth contact potential, held to 1e-6 (measured 1.7e-7). Without the term the dynamic gradients are off by more than a hundred times the tolerance. Only nodal conditions are followed: a `relative` rigid condition carried into a later step is refused by the adjoint solve, which does not reduce dependent entries. A list of States that starts inside such a step (a resumed run) is refused, since the state the offset was read at is not in it.

## 6. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| S1 | How a run is differentiated | (a) Adjoint per converged step, with the tape used only for one residual evaluation. (b) Tape the whole run including Newton iterations | (a). Memory and cost do not grow with the number of Newton iterations, and the result does not depend on how the solve converged | Warp team |
| S2 | The exact-tangent contract | Every term must be able to return the true derivative of its residual, apart from the tangent Newton uses | Keep `linearize(exact=True)` as part of the `Term` contract, with a finite-difference test per term | Steve, Jeff |
| S3 | Choices that are not differentiable | Contact pairs and gates, the slack corner of a spring, step sizes, line search and quasi-Newton history | Hold each fixed at its converged value. The gradient is then that of the path actually taken. State this in the documentation of every gradient | Warp team, Steve |
| S4 | Which parameters are differentiable | (a) Only material parameters. (b) Every parameter a term holds as a device array | (b): material, pressure, `kc`, spring curve, truss area, modulus and rest length, prescribed values. Node coordinates later. Built as (b) for all of these; of the prescribed values, for the `scale` of `normal displacement` (the adjoint and the sweep over steps, not the forward sensitivities; [constraints.md](constraints.md), section 4). Still open | MJ, team |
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
| Patch | The flat template, through the prestrain F0 of each element | `<part>.prestrain` and `sensitivity/template.py` (section 16) |

## 9. Reserved

- **Gradients through a change of contact pairs.** The pair list is piecewise constant in the positions.
- **Shape gradients.** Derivatives with respect to node coordinates.
- **Gradients with respect to step sizes** chosen by the time step controller.
- **Single-precision reverse passes.**

## 10. Depends on

State apart from the model, and one implementation of each term for forward and reverse (run path, sections 4 and 7).

## 11. Forward sensitivities

Built November 30, 2026, as a first template: `sensitivity/forward.py`, tests in `tests/test_forward_sensitivity.py`, an example in `examples/chordae/chord_parameter_jacobian.py`.

**Why.** The adjoint gives the derivative of one scalar output with respect to every parameter. Some questions run the other way: the sensitivity of many outputs (every node position of a surface, thousands) to a modest number of parameters (the rest lengths or areas of the chords of a valve, tens to hundreds). That matrix is the Jacobian of a Gauss-Newton or Levenberg-Marquardt fit of a shape, and its singular values say which combinations of the parameters the outputs determine. FEBio's optimization module is Levenberg-Marquardt with a Jacobian from finite differences of whole runs, by our reading of `FEBioOpt`. One adjoint per output row would cost thousands of sweeps. In the forward direction the cost follows the number of parameters, and the right-hand sides of all of them share one factorization.

### Equations

At a converged static state, R(u, p) = 0 with K = -dR/du the exact tangent. For a parameter direction dp:

    K du = dR/dp dp

One column per direction, all with the same K. Constrained components carry no sensitivity: their rows of K are identity and the right-hand side is masked, as in the adjoint.

Through a dynamic run, step n solves R_n(u_n; s_{n-1}, p) = 0, where s = (u, v, a) and v_n, a_n follow from u_n and s_{n-1} by FEBio's update (`FESolidSolver2::UpdateKinematics`; `analysis/dynamics.py`, `_kinematics`):

    a_n = (u_n - u_{n-1}) / (beta dt^2) - v_{n-1} / (beta dt) + (1 - 1/(2 beta)) a_{n-1}
    v_n = v_{n-1} + ((1 - gamma) a_{n-1} + gamma a_n) dt

The residual reads them through the inertial and damping forces, R_n = (terms at u_n) - M (alpha_m a_n + (1 - alpha_m) a_{n-1}) - C M v_n. The update is linear and these forces are linear in v and a, so the linearization of the step is

    K_n du_n = dR_n/dp dp - M dam0 - C M dv0
    (dv_n, da_n) = the update applied to (du_n, du_{n-1}, dv_{n-1}, da_{n-1})

where dv0 and dam0 are what the update gives from ds_{n-1} with du_n = 0, and K_n is the exact tangent of the step, with alpha_m M / (beta dt^2) and C gamma M / (beta dt) in it. dR_n/dp includes the inertial and damping forces where the mass or C follow the direction (the area of a truss; the C of a mass damping load). The sweep carries (du, dv, da) from the first state to the last. It is the same linearization the reverse sweep of section 5 carries backward: there one transposed solve per state and output, here one solve per state with a right-hand side per direction.

At the ends: a run from rest starts with du = dv = 0; where a load acts at time zero, FEBio's initial accelerations M a_0 = F(0, p) give M da_0 = d(F - M a_0)/dp dp, one solve with the mass matrix. A state of a static step reads nothing of the state before it, so it is the static equation alone; a dynamic step after a static one starts with dv = da = 0 and du passed on (`enter_step`).

### What is held fixed

What the reverse sweep holds (decision S3): the step sizes, whatever chose them; the contact pairs of each converged state; the side of a corner each element is on; the path of the line search and of a quasi-Newton strategy, which leave no trace in a converged state. The sensitivity is that of the steps actually taken.

### Which parameters

Every array of `System.parameters()`, as for the adjoint (decision S4): material parameters, pressure, `kc`, truss area, modulus, rest length and anchor position, spring parameters, the scale of a nodal load, the vector of a body force, the `C` of a mass damping load. A direction is a dict from the names of those arrays to arrays of their shape; `unit_directions` makes one per scalar. Not parameters, as for the adjoint: prescribed values, a density, node coordinates of solids and shells.

### As built

| Function | What it returns |
| --- | --- |
| `parameter_sensitivity(system, state, directions, linear_solver)` | du/dp dp at a converged static state, (directions, entries, 3). The counterpart of `parameter_gradient` |
| `run_sensitivity(system, states, directions, linear_solver, at=(-1,))` | The same through a run with a dynamic step, at the states named. The counterpart of `run_gradient` |
| `displacement_jacobian(system, states, directions, entries, at=-1)` | The Jacobian of the displacements of chosen entries at one state, (3 x entries, directions); static or dynamic |
| `output_jacobian(system, states, directions, output, at=-1)` | The Jacobian of any outputs of one state, (outputs, directions): `output` is a callable of a State that returns an array (chord tensions, a contact measure). The output is differenced along the direction and its forward column together, df = df/du du + df/dp dp, so an output that reads the parameters directly has its direct part in the result. Two evaluations of the output per direction; nothing is solved again |
| `unit_directions(system, parameters, entries)` | One direction per scalar of the arrays named, with labels |

The right-hand sides go to the linear solver together: `Factors.back_solve_many` ([linear_solve.md](linear_solve.md), "Several right-hand sides in one call"). The host sparse LU takes them as one matrix; cuDSS takes `batch` columns per call (256 at most by default), on the factors of the same solver that serves a vector; the Krylov solvers take them one after the other.

### Directions that share an evaluation

The residual differences are the part of the cost that grows with the number of directions. Two parameters that act on no entry in common can be moved in one evaluation: the difference at the entries of each is its own column, as in the coloring of a sparse Jacobian (Curtis, Powell and Reid, 1974). For that the sweep has to know which entries a parameter acts on, and only the term can say. `Term.parameter_entries(key)` is that statement, optional: for an array with one row per element, the entries whose residual changes with each row, through this term or any other that reads the array. A truss states its two ends for its area, rest length and anchor positions (its force, its mass and a body force on it all act there); a spring domain states the two ends for the rest lengths of each discrete set. Material arrays shared by a part state nothing and are differenced one direction at a time, as before.

With `share=True`, the default, directions over one such array are put into groups by a greedy pass, a direction joining the first group in which nothing reaches its entries. Entries whose components are all constrained in the analysis step do not count, since their rows are masked: chords that meet at a fixed papillary tip can share, chords that meet at a free junction cannot. A direction that reaches no free entry has a zero column and is not evaluated. The columns are those of one direction at a time, to round-off.


Two references, both of this code, since FEBio has no sensitivities of a solution.

- **The adjoint, contracted both ways.** For a random weight w on every displacement component, w . (du/dp dp_j) from the forward columns against the gradient of J = w . u from `parameter_gradient` or `run_gradient`. The two share the exact tangent and nothing else.
- **Central differences of whole runs** at two steps, extrapolated to step zero (Richardson), which share nothing with either.
- **For `output_jacobian`**: the axial forces of the trusses of `ch_truss_rest_length`, static and through dynamic steps, against `chord_tension_gradient` (the adjoint with the direct part added) for random weights on the trusses, held at 1e-6 of the largest gradient entry of each array.

Measured on CPU with the default difference of the residual (central, relative step 1e-5), inputs converged to `dtol` 1e-11; "against the adjoint" is the largest difference over the scalars of a parameter array, relative to the largest gradient entry of that array:

| Case | Directions | Against the adjoint |
| --- | --- | --- |
| `ch_truss_rest_length`, static: modulus, areas, rest lengths, anchor positions, nodal loads | 29 | 3e-10 |
| `hex8_pressure`, static: material, follower pressure | all | below 1e-6 (the test's bound) |
| `sh_lee_sacks_pressure`, 6 dynamic steps: material, pressure, mass damping `C` | 6 | 9e-10 |
| `bk_mass_damping`, 5 dynamic steps from initial accelerations | 4 | 3e-10 |
| `sh_self_contact_fold`, 30 dynamic steps, smooth contact tier; contact starts on the way | 5 | 1.2e-7 |
| `vl_fold_truss_chords`, dynamic closure with truss chords, smooth contact and smooth tension-only trusses | 35 of 73 | 1.4e-7 (an anchor position); 3e-9 or better for the others |

The tests hold these at 1e-6, and the differences of runs at 1e-5 of the largest entry of a column. With the tangent Newton uses in place of the exact one (FEBio's symmetrized pressure stiffness) the columns are off by more than a percent, which a test asserts; with the inertial term left out of the sweep four dynamic tests fail (tried once, by hand).

### Cost against the reverse sweep

Per state of the run, with T_f a factorization (with the analysis where the pattern changed), T_s(k) a substitution with k right-hand sides, T_tape one reverse pass of the residual and T_R one evaluation of the residual, or of the part of it a direction acts on:

| | Linear algebra | Residual work | Gives |
| --- | --- | --- | --- |
| Reverse sweep, one output | T_f + T_s(1), with the transposed matrix | T_tape | One row of the Jacobian: one output, all parameters |
| Forward sweep, k directions | T_f + T_s(k) | 2 k T_R | k columns of the Jacobian: all displacements, k directions |

So for a Jacobian of m outputs by k parameters the reverse way costs m sweeps and the forward way one sweep whose cost grows with k through T_s(k) and 2 k T_R. The forward way is the cheaper one when k is well below m; for one scalar objective (m = 1) the reverse sweep is, and it stays the way to get a gradient. T_s(k) grows far slower than k (0.9 ms for one right-hand side and 10.6 ms for 144 on a matrix of 30,000 unknowns, [linear_solve.md](linear_solve.md)), so past a few directions the residual work decides, which is what decision F1 and `local` are about.

**Measured** on November 30, 2026, on one Quadro RTX 8000 that another job was also using, with the `cudss` solve (nvmath-python 1.0.1, cuDSS 0.8.0.10): the closure of the open mitral input of section 5 (FEBio model repository, project 134: 7,200 quad4 shells, 100 chord springs, self-contact with the smooth tier; 44,646 unknowns, 245 dynamic steps, converged as the input asks). The directions are the rest lengths of the 100 chords, one each; the outputs are all 44,646 displacement components at the end of the run. Each number is one run, not a mean. `examples/valve/closure_jacobian.py` repeats the measurement.

| Measured | Seconds | Of which |
| --- | --- | --- |
| The forward run | 72 | |
| One reverse sweep: one output, all 161 parameters | 29.3 (twice) | 148 analyses of the pattern, 14 s |
| Forward sweep, 1 direction (`local=True`) | 27.9 | Analysis and factorization 24.2 s, substitutions 0.5 s, columns 0.6 s |
| Forward sweep, 16 directions (`local=True`) | 32.1 | Analysis and factorization 25.1 s, substitutions 1.1 s, columns 2.5 s |
| Forward sweep, 100 directions (`local=True`) | 48.0 and 48.4 | Analysis and factorization 23.7 s, substitutions 3.6 s, columns 13.1 s |
| Forward sweep, 16 directions, the whole residual differenced | 38.5 | Columns 10.3 s |

Readings.

- **A forward sweep costs a fixed 28 s and about 0.2 s per direction** on this model: 0.13 s per direction in the residual differences of the 245 states and 0.04 s in substitutions. The fixed part is that of a reverse sweep: the tangent of each state, the analysis where the contact pattern changed and the factorization.
- **Against one reverse sweep** (29.3 s): the forward sweep costs the same for a handful of directions (about 8) and more beyond, 1.6 times as much for 100. For one scalar output the reverse sweep stays the cheaper one, and its cost does not grow with the number of parameters.
- **Against k reverse sweeps, or a Jacobian by rows.** The 44,646 by 100 Jacobian took 48 s. By rows it would take one reverse sweep per output component, 44,646 of them; even a hundred chosen outputs would take 100 sweeps, about 49 minutes. By finite differences of runs, as FEBio's optimization does by our reading, it would take 100 more closures at 72 s, two hours. With m outputs and k directions the forward sweep is the cheaper one here when 28 + 0.2 k is below 29 m: from the second output on for any k below about 150, and from the third for any k below about 300.
- **The whole residual costs four times the chord term alone** per direction (0.64 s against 0.16 s), which is why `local` exists (decision F2). These figures are for one direction at a time; see "With shared evaluations" below.
- **The two sweeps agree.** For a random weight on every displacement component, the forward columns of the 100 rest lengths against the gradient of the reverse sweep: within 5e-12 of the largest gradient entry. (The chord law of this input is linear in the rest length on each side of its corner, so the difference of the residual is exact to round-off here.)
- **Singular values of that Jacobian**, without scaling of the columns: the largest 61, then 10.2, 9.7, 7.8, 6.9; 34 of the 100 above a hundredth of the largest, 94 above 1e-8 of it, and six at round-off. Which chords the six belong to was not examined (chords that are slack at every state would give zero columns). No clinical conclusion is drawn from one model.

**With shared evaluations** (built after the table above; same day, same GPU, which was busier: the closure took 114 s against 72 s, so these seconds compare with each other and not with the table). The 100 chord rest lengths fall into two groups, so the residual work no longer grows with their number:

| Measured | Seconds | Residual differences |
| --- | --- | --- |
| One reverse sweep | 47.0 | |
| Forward sweep, 1 direction | 44.6 | 2.0 s in 490 evaluations of the chord term |
| Forward sweep, 16 directions | 47.6 | 1.6 s in 980 |
| Forward sweep, 100 directions | 55.9 | 1.8 s in 980; one direction at a time took 49,000 evaluations and 13.1 s in the table above |

The forward sweep for 100 directions is then 1.19 times one reverse sweep in the same session (1.64 times before), and what still grows with the number of directions is the substitutions (5.8 s for 100) and the copies of the columns. The columns agree with the reverse sweep to 6e-12 and the singular values are those above. The whole-residual figure and the crossover of the readings above were not measured again; with shared evaluations the crossover moves in favor of the forward sweep.

Not measured: a model with truss chords at this size (the public valve inputs with trusses are not read yet); the host sparse LU at this size; more than 100 directions; a GPU with nothing else on it; the memory in use. On the small cases of the tests the sweep was not timed.

### Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| F1 | How the columns dR/dp dp are formed | (a) Forward-mode differentiation of the kernels. (b) The tape, one reverse pass per row of the residual. (c) A central difference of the residual in the direction, at the converged state | (c), as built. Warp 1.19 differentiates kernels in reverse mode only, by our reading, so (a) is not there to use; one reverse pass gives lambda . dR/dp for one lambda, so (b) costs a pass per residual component. (c) is a difference of one residual evaluation with nothing solved again: exact to round-off where the residual is linear in the parameter (pressure, modulus, area, `kc`), second order in the step otherwise (measured: 1e-9 of the adjoint or better with a relative step of 1e-5), fourth order with `stencil=4` (1e-11 on the same cases). Its cost is two residual evaluations per direction and state, or per group of directions where they share (F7). If Warp gains a forward mode, (a) replaces it without a change of interface. A question for the Warp team | Warp team |
| F2 | Which terms are differenced | (a) The whole residual. (b) Only the term that holds the arrays of the direction, with the mass where it follows them (`local=True`) | (a) is the default because it assumes nothing; (b) is what makes a parameter of a small part cheap (the chords of a valve) and is right when no other term reads the array. One case is known where it is not: the area of a truss under a body force, which reads it. Open: whether terms should declare which arrays of other terms they read, so that (b) can be the default | MJ, Warp team |
| F3 | The step of the difference | Relative to the values the direction moves (`rel_step`, 1e-5), or given by the caller (`steps`) | Relative, with the largest value of the array standing in for a value that is zero or below 1e-9 of it (a coordinate at the origin). A step that carries a parameter across a corner of a law within h differences across it: the smooth laws are the answer, as for the differences of section 5. Found while building: a floor of a thousandth of the array's largest value gave a wrong column for a smoothing strain of 0.02 beside a modulus of 1.5e5 in one array, so the floor is far lower | MJ |
| F4 | Columns per call of the solver, and memory | All directions at once; or in batches | Batches of at most 256 columns for the direct solve (`batch`). The sweep holds seven arrays of directions x entries x 3 doubles on the device: 0.25 GB for 100 directions at 44,646 unknowns. Past that, run the directions in groups: the sweeps are independent | Warp team |
| F5 | Where the solve with several right-hand sides lives | (a) `back_solve_many` on the factors `factor` returns, beside `back_solve`. (b) `solve` and `back_solve` accepting a matrix | (a), as built: one new method and one new argument (`columns`, read by cuDSS only), with every existing call unchanged. The names are for MJ to settle | MJ |
| F7 | Whether terms state which entries a parameter acts on | (a) No statement: one direction per evaluation. (b) An optional `Term.parameter_entries(key)`, which trusses and springs implement, and directions that reach no free entry in common share an evaluation (`share`) | (b), built on MJ's word of November 30 ("Yes, build it"), with sharing on by default: the columns are the same and the residual work for per-element parameters stops growing with their number. The statement must be complete, including what other terms do with the array; a test shows that an incomplete one gives wrong columns. Open: the name; whether shells and solids should state it for per-element parameters when they have some; whether the same statement should drive `local` (F2) | MJ, Warp team |
| F6 | Names and shape of the interface | `parameter_sensitivity`, `run_sensitivity`, `displacement_jacobian`, `output_jacobian`, `unit_directions`; directions as a list of dicts keyed like `System.parameters()`; results as host arrays, as `run_gradient` returns | As built, parallel to `parameter_gradient` and `run_gradient`. Outputs other than displacements go through `output_jacobian`, by a difference of the output (the choice of F1, for the same reason). Open: the name; and whether an output should be able to read the velocity and acceleration of the state, whose columns the sweep has and does not hand out | MJ |

### Not built

- **The factors of the Newton solve are not reused.** The sweep runs after the run, on the stored states, and factors the exact tangent of each once more, as the reverse sweep does. A sweep carried along with the run would save that factorization where Newton's tangent is the exact one. With cuDSS, factors that serve a vector and a matrix right-hand side alike are in place since December 3 ([linear_solve.md](linear_solve.md), "Several right-hand sides in one call").
- **The transpose solve of cuDSS 1.0** would serve the reverse sweep, not this one; it was built and measured on a branch at `f2aafcd`: the same gradients, no gain on the current workloads, not merged ([record](../../findings/2026-12-20_cudss-transpose-adjoint.md)).
- **Sharing for directions over several arrays, or over arrays that are not per element.** A direction that moves two arrays is differenced on its own, as is a material parameter of a part.
- **Outputs that read the velocity or the acceleration**, and second derivatives.
- **Material history**: carried since December 2, 2026 (section 7, "Through material history"), with the directions differenced one at a time. **A density as a parameter, sticky contact**: as for the reverse sweep.

## 12. Reach and coloring, as a shared tool

Built December 2026 as a first template: `assembly/coloring.py`, tests in `tests/test_tangent_coloring.py`, a tool in `tools/check_tangent.py`. MJ asked on November 30 whether the sharing of section 11 generalizes; this is the general form and its first other use.

**The idea.** A residual is a sum of local pieces: perturbing one unknown, or one parameter of one element, changes it at a few entries only. Two perturbations that change no entry in common can be made in one evaluation, and the change at the entries of each is its own column. This is the coloring of a sparse Jacobian (Curtis, Powell and Reid, 1974). All it needs is the reach of each perturbation, the entries it can change, and `disjoint_groups(reaches, n)` does the grouping, by a greedy pass.

| Perturbation | Where its reach comes from | Used by |
| --- | --- | --- |
| A parameter of one element | The term states it: `Term.parameter_entries` (trusses, springs) | `share` of the forward sensitivities (section 11) |
| An unknown (the displacement of an entry) | Nothing to state: the column of the pattern of the assembled tangent | `tangent_by_differences`, `check_tangent` |

### The tangent against the derivative of the residual

Decision S2 asks every term for a tangent that is the derivative of its residual, "with a finite-difference test per term". Those tests exist per term on dense matrices of a few elements, with two evaluations per unknown. `check_tangent(system, state, before)` does it for a whole model at any state: the entries are grouped so that no two of a group share a row of the tangent's pattern, each group is moved one component at a time, and -dR/du is read off block by block and compared with the tangent the terms assemble. Six evaluations per group, whatever the size. For a state of a dynamic step the velocity and acceleration follow the displacement by FEBio's update, so the mass and damping parts of the tangent are checked with the rest. FEBio's counterpart, by our reading, is the tangent diagnostic of `FEBioTest`, which works element by element.

Measured on CPU with a step of 1e-6, the largest difference relative to the largest entry of the tangent:

| Case, at the last state of its run | Entries | Groups | Evaluations, grouped and one unknown at a time | Exact tangent | The tangent Newton uses |
| --- | --- | --- | --- | --- | --- |
| `ch_truss_rest_length` | 4 | 1 | 6 and 6 | 4e-10 | the same tangent |
| `hex8_pressure` | 8 | 7 | 42 and 24 | 1e-10 | 12 percent (the symmetrized pressure stiffness, section 4) |
| `sh_lee_sacks_pressure`, dynamic | 98 | 18 | 108 and 444 | 3e-10 | the same tangent |
| `bk_mass_damping`, dynamic | 8 | 7 | 42 and 24 | 2e-12 | 5e-4 (FEBio's damping stiffness, section 4) |
| `sh_self_contact_fold`, dynamic, smooth contact | 152 | 22 | 132 and 864 | 3e-10 | the same tangent |
| The same with FEBio's form of the contact potential | 152 | 22 | 132 and 864 | 5e-4: not a derivative (section 4; decision K7) | the same |
| `vl_fold_truss_chords`, dynamic, smooth contact and trusses | 155 | 24 | 144 and 870 | 2e-10 | 4e-5 (damping) |

At size, on the closure of the open mitral input (44,646 unknowns, smooth contact tier, at the last of its 245 states; one Quadro RTX 8000 that other jobs were using, one run, `tools/check_tangent.py` with the `cudss` solve for the run): 84 groups, so 504 evaluations of the residual where one unknown at a time would take 86,400; 3.4 s; the exact tangent is the derivative to 2.8e-9 of its largest entry. Not measured: the tangent Newton uses on this input, other states of the run, CPU at this size.

So the check finds each of the known tangents that are not derivatives (section 4), from the outside and without a line per term. On a model of one element it costs more than one unknown at a time (every node couples to every other); the gain starts at a few dozen entries.

### The same rows by the tape

`tangent_by_tape(system, state, before)` reads -dR/du off reverse passes of a `wp.Tape` over the forward kernels (the kinematics update, every term's `update` and `residual`, the inertial and damping forces), the kernels the adjoint already runs backward. One pass seeded at a residual component gives that row of dR/du; rows whose rows of the pattern share no column are seeded together, so it takes three passes per group after one recorded evaluation. There is no step to choose, and what `update` decides (contact pairs) is held, since nothing is evaluated away from the state. `check_tangent(..., method="tape")` and `tools/check_tangent.py --tape` compare it with the assembled tangent. This is option (b) of decision S10 in a form that can be run on a whole model.

Measured on CPU, the largest difference between the assembled exact tangent and the tape's, relative to the largest entry: 6e-16 or better on `ch_truss_rest_length`, `ch_spring_chords`, `hex8_pressure`, `sh_lee_sacks_pressure` (dynamic), `bk_mass_damping` (dynamic), `sh_self_contact_fold` (dynamic, smooth contact), `vl_fold_truss_chords`, `se_patch_to_target` (`sliding-elastic`) and `sl_fixed_curve` (`slide-line`). So for every term tried, the hand-written exact tangent and Warp's differentiation of the residual are the same derivative to round-off, which is a sharper statement than the 1e-10 a difference can give.

At size, on the closure of the open mitral input (44,646 unknowns, last of 245 states, smooth contact tier; one Quadro RTX 8000 that other jobs were using, one run, `tools/check_tangent.py --tape`): 84 groups, 252 reverse passes, 2.8 s; the assembled exact tangent and the tape's agree to 6e-16 of the largest entry.

Two things found on the way.

- **The contact term did not pass its dependence on the displacements to a tape**: its array of current positions was made without a gradient, so the first comparison was off by 4e-3 with contact. Nothing used that dependence before (the reverse sweep needs what a step passes to the step before, which goes through the velocity and acceleration). The array now carries a gradient (`contact/in_run.py`).
- **The tape sees only what is recorded.** With FEBio's form of the contact potential the weights of the contact points follow the current configuration and are computed outside the recorded kernels. The tape then holds them, as FEBio's tangent does, and reproduces that tangent to round-off, while the differences move them and show it is off from the derivative by 5e-4. So the differences stay the judge of whether a tangent is a derivative; the tape is the sharper comparison where the dependence is recorded, and a tangent from the tape is exact only for a term whose whole dependence on u is in its kernels.

**What it does not show.** A coupling that the terms left out of the pattern is not attributed correctly; its part of the difference lands in another block of the same group and shows as a difference there, so the check fails, though the block it names is then not the cause. The residual is evaluated as `update` gives it at each perturbed state, so a term that makes choices there (contact pairs) is differenced at fixed choices only as far as a step of 1e-6 does not change them.

### Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| G1 | Where the grouping lives | (a) In `sensitivity/forward.py`, where it was first written. (b) A module of its own that both uses share | (b), as built: `assembly/coloring.py`. The name and the place are for MJ to settle | MJ |
| G2 | Whether the whole-model tangent check replaces the dense per-term checks in the tests | (a) Keep both. (b) Move the per-term checks to it | (a) for now: the per-term checks compare with closed forms as well. New terms could start with `check_tangent` on a small run | Steve, Jeff, MJ |
| G3 | Tangents from the residual by the tape with grouped seeds (decision S10, option b) | With the same groups, a reverse pass seeded on one group of rows gives those rows of dR/du: a tangent of a term from its residual, in a fixed number of passes | Built as a comparison (`tangent_by_tape`), on MJ's word of November 30 to keep going. Not built: using it as the tangent of a solve or of the adjoint for a term that has no exact tangent of its own (FEBio's form of contact would need its weights recorded first), and the columns dR/dp of section 11 by the same route (decision F3 would go for per-element parameters). A question for the Warp team: whether many seeds per pass is the intended way to get a sparse Jacobian from a `wp.Tape`, and whether replaying one tape many times is as cheap as it should be | Warp team, MJ |
| G5 | FEBio's tangent and the derivative: which to keep, and which Newton uses | (a) Only FEBio's. (b) Only the derivative. (c) Both, per term, as `linearize(exact=...)` has it | (c), as the code is. The tangent is not part of the mechanics: the converged state is that of the residual, which stays FEBio's, whatever tangent Newton used. FEBio's tangent matters for one thing, running as FEBio runs (iteration and step counts, which the suite compares and the time stepper acts on), so it stays a named value of each choice. The derivative is needed wherever a sensitivity is taken, and there it is not a choice. For most terms the two are the same (checked above to round-off); they differ in the six cases of section 4. Which one Newton uses by default is decided case by case from measurements and by MJ ([deviations.md](deviations.md), section 0), not by a rule. Open, and made possible by this section: FEBio's form of the contact potential with the derivative of its own force as the tangent, which would keep FEBio's contact forces and still give right gradients; not built | MJ, Steve |
| G4 | Per-element parameters of shells and solids | They state nothing yet; material arrays are per part | When a per-element material map exists, its domain states the nodes of each element, and the directions share as chord parameters do | MJ |

Does not apply, and is not planned: anything that passes through a solve (differences of whole runs couple everything), and parameters shared by a whole part.

## 13. A fit with the Jacobian

Built December 2026: `sensitivity/fit.py` (`levenberg_marquardt`, a plain implementation on the host, so that examples and tests need no library), `examples/chordae/fit_chord_lengths.py`, `examples/valve/fit_chord_lengths.py`, tests in `tests/test_fit_with_jacobian.py`. This is what the forward sweep of section 11 was built for and had not been used for.

**The method.** For residuals r(x) with Jacobian J, the step solves (J^T J + mu diag(J^T J)) d = -J^T r, is taken if it lowers the misfit, and mu is lowered or raised accordingly (Levenberg 1944, Marquardt 1963). A parameter whose column of J is zero stays where it is. FEBio's optimization module has the same method with a Jacobian from finite differences of whole runs, by our reading of `FEBioOpt`: one more run per parameter and iteration. Here an iteration is one run and one forward sweep, whatever the number of parameters.

### Four chords on a patch

The problem of `recover_chord_lengths.py`: nine quad4 shells held by four truss chords; the target is the model's own shape with the rest lengths changed by 2 to 5 percent; the unknowns are the four lengths. Measured on CPU:

| Way | Runs | Other work | Lengths recovered to |
| --- | --- | --- | --- |
| Levenberg-Marquardt with the forward Jacobian | 5 | 4 Jacobians (one factorization and four substitutions each) | 2e-14 |
| The gradient of the misfit from an adjoint solve, with L-BFGS-B (`recover_chord_lengths.py`) | 11 | 11 adjoint solves | 1e-14 |
| Levenberg-Marquardt with a Jacobian by finite differences of runs (SciPy `least_squares`, 2-point), which stands in for FEBio's way | 35 | | 2e-16 |

The misfit falls to 1.9e-3 of the start, then 5e-9, 7e-17 and 1e-25: the convergence of a fit with the right Jacobian near its solution. The chord tensions come out to 3e-12. The target is the model's own result, so this is the best case.

### One hundred chords on the mitral closure

`examples/valve/fit_chord_lengths.py`: the closure of the open mitral input (44,646 unknowns, 100 chord springs, smooth contact tier, `dtol` tightened to 1e-6). The target is the closure with every rest length changed by a random amount within 3 percent; the fit starts from the lengths of the input. One run, on one Quadro RTX 8000 that other jobs kept at 100 percent, so the seconds are far above those of section 11 (the target closure took 252 s against 72 s on a quieter day):

| Accepted step | Misfit, of the start | Closures so far | Minutes |
| --- | --- | --- | --- |
| 1 | 1.4e-2 | 2 | 12 |
| 2 | 2.3e-4 | 3 | 19 |
| 3 | 2.6e-6 | 4 | 25 |
| 4 | 1.9e-7 | 5 | 31 |
| 5 | 7.6e-9 | 6 | 37 |
| 6 | 1.8e-10 | 7 | 43 |

Readings, and what was not obtained.

- **Six steps were taken one after the other, a closure and a sweep each**, with no step refused, and the misfit fell by a factor of 10 to 100 per step: steady, and slower than the quadratic convergence of the patch. Why it is slower was not examined (the candidates: the corner of the chord law and the contact pairs, which the Jacobian holds; the weakly determined directions of section 11).
- **Then the fit stopped gaining.** The seventh step was refused again and again for forty minutes, a closure each time, and the run was stopped by hand. The likely floor is the solver tolerance of the closures; that was not confirmed.
- **How well the lengths were recovered is not known.** The run printed the misfit per step and the lengths only at its end, which it did not reach. The example now prints the error of the lengths at every closure and takes a count of closures (`max_evaluations`, 7 by default), so a repeat tells this in about the time above. It was not run again.
- **Against finite differences of runs**: each of these iterations would take 100 more closures for the Jacobian, about 7 hours each at the 252 s of this day, where the sweep took a few minutes.

### Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| H1 | Whether the package has a fit of its own | (a) A plain Levenberg-Marquardt here. (b) SciPy's `least_squares` with the Jacobian passed in. (c) None: examples only | (a) for the examples and tests, since SciPy is not a dependency; it is some sixty lines and makes no claim beyond that. A user with SciPy can pass `displacement_jacobian` to `least_squares` as it is | MJ |
| H2 | An input for a fit | FEBio's optimization input (`op` files: parameters by FEBio's names, an objective, the method) | Not built. Decision S5 (parameter names as FEBio writes them) comes first. With it, the suite's `op` problems could be run with this Jacobian and compared with FEBio's result | Steve, MJ |
| H3 | Targets that are not the model's own shape | A distance to a surface from an image, as in FINESSE; weights; regularization of the directions the data do not determine | Not built and not examined: with such a target the misfit does not reach zero, and the singular values of section 11 say which combinations would need a prior | MJ |

## 14. Gradients through history

Design only, December 2, 2026 (Handoff K, K3-4). There is no code for this section. It says what the reverse sweep of section 2 needs once a step reads something that an earlier step left and that is not the displacement, velocity or acceleration: where the anchors of a tied or sticky interface go, and what a material with history would need of the State and of the terms. The first case to build is the anchors, once the State carries them (thread K2 of Handoff K); the material part was design when this was written. Since then the first material with history is on `main` (FEBio's `viscoelastic`, [materials.md](materials.md), "History at the integration points"): its history is in device arrays of the brick domain, a committed and a trial one, and every converged State holds the pair its time step started from and ended with (`State.history`). That is the split the tables below ask for, for that one kind of history, with the arrays owned by the term and referenced by the State. The reverse sweep through it is on `main` as well (section 5, "Through material history"): it carries q_bar, which is the hbar of this section for that one kind of history, with two reverse passes of the tape of a step. What stays design here is the rest of the table below: the anchors, the multipliers, the kept velocity, and the question of where history lives (S11), which that work answers for a material with arrays owned by the term and referenced by the State.

### What history there is

"History" here is anything a term keeps from one converged state to the next. Today each such term keeps it itself, between calls, and gives a host copy to the restart record (`Term.restart_data`). The adjoint refuses every one of them but the last (`adjoint_ready` False, or a refusal of its own), because linearizing at a stored State would bring the term to that State with the history of whichever state it saw last.

| History | Where | How it is set | Kind |
| --- | --- | --- | --- |
| The attachment of a node of a `sticky` interface: facet and facet coordinates | `contact/sticky.py` | In the update after an iterate, when the node comes within `snap_tol`; released on `max_traction` | An event, decided at an iterate |
| The anchor of a tied interface | Thread K2 | At activation, never released | An event, decided at a converged state |
| The multiplier of an augmented constraint (`node distance`, `linear constraint` set) | `constraints/` | Summed over the augmentations of every time step, each from a converged iterate | A sum over iterates |
| The distance of a `node distance` at activation; the offset of a `relative` condition | `constraints/`, `discretization/fields.py` | From the state a step starts from | A function of one earlier state |
| The rotation of a beam's sections | `elements/beam_domain.py` | Composed from the increments of every iterate | A function of the iterates |
| The velocity a static step keeps after a dynamic one | [steps.md](steps.md), section 13 | From the last dynamic state, and by the predictor | A function of earlier states |
| The internal variables of a material (viscoelastic stresses, plastic strain, damage) | `elements/brick_domain.py`, `materials/history.py`: FEBio's `viscoelastic` on hex8, penta6 and shells | At the converged state of every time step, from the one before. In a dynamic step with alpha_f below 1 from the deformation at alpha_f x + (1 - alpha_f) x_n, as FEBio ([dynamics.md](dynamics.md), section 12) | A function of the state and of the history before it |

### The sweep with history

Write h_n for all history of state n. A step solves R_n(u_n; s_{n-1}, h_{n-1}, p) = 0 and then sets h_n = H_n(u_n, s_{n-1}, h_{n-1}, p). For an output J the sweep of section 2 gains one more adjoint, the sensitivity of J to the history in hand, and three lines:

    g           = dJ/du_n as accumulated, plus what v_n, a_n and h_n pass to u_n:  g += (dH_n/du_n)^T hbar_n
    K_n^T lambda_n = g
    dJ/dp      += lambda_n . dR_n/dp + hbar_n . dH_n/dp
    hbar_{n-1}  = lambda_n . dR_n/dh_{n-1} + (dH_n/dh_{n-1})^T hbar_n

K_n = -dR_n/du_n at fixed h_{n-1}: the exact tangent of the step, as now. Nothing else changes: one transpose solve per step, and one reverse pass of the kernels of the step, which now include the kernel that writes h_n.

### What it needs of the State

| Need | Why | Today |
| --- | --- | --- |
| History in the State, as device arrays by term and name, with `requires_grad` | The sweep linearizes each stored State with the history that State was solved with, and seeds and reads the gradient of every history array | In the terms; host copies in `State.restart.terms` for a restart. For a material with history: device arrays of the domain, referenced by `State.history` |
| Two sets per time step: the history a step starts from (read only) and the one it leaves | A step is then a function from one State to the next, also for history, and a failed time step leaves nothing to undo. It is the split of trial and committed history that section 3 asks of the material layer, moved to the State | `commit` and `rollback` on the term. For a material with history: a committed and a trial array, and the pair in every converged State |
| Events stored with the State | Which facet a node is attached to, which pairs are in contact: integers, held as found in the forward run (decision S3) | Contact pairs are frozen per converged State; attachments are not stored per State |

The restart record then needs nothing of its own for these terms: what a restart writes is the history of the State.

### What it needs of the terms

| Need | Why |
| --- | --- |
| `update` and `residual` read history from the State they are given and from nowhere else | So that the same call serves the forward step, the reverse pass and a linearization at any stored State |
| The history a term leaves is written by a kernel with declared inputs and outputs, each element once | A tape then gives dH/du, dH/dh and dH/dp with no second implementation |
| `linearize(exact=True)` is the derivative of the residual at fixed incoming history | For a material that updates its history inside the stress evaluation this is the consistent (algorithmic) tangent, which includes how the internal variables of the time step follow the strain of the time step. FEBio's tangent for such a material may or may not be that; it is checked per material against differences of the stress, as every tangent is |
| A statement, per term, of what is held | The integer part of an event is held. The continuous part may be differentiable (below) |
| Where a term cannot do this, `adjoint_ready` False and a reason | As now |

### Three kinds, and what a gradient means for each

- **A function of earlier converged states** (a material's internal variables, the activation distance, a `relative` offset, the kept velocity). Differentiable: the lines above are the derivative of the run, to the tolerance of its solves.
- **An event at a converged state** (a tied anchor chosen at activation). The facet is held. The facet coordinates are the closest-point projection of the node at the state of the event, a smooth function of that state while the projection stays inside the facet: with the projection kernel on the tape of that one step, dH/du carries the gradient back through where the anchor was placed. Without it the anchor is a constant and the gradient misses that path. Between events the term is a set of linear springs with a constant tangent, so the reverse sweep sees nothing special there.
- **A function of the iterates** (a sticky attachment made in the update after an iterate; a multiplier summed over augmentations; the rotations of a beam). The forward result depends on the path of the Newton iteration: on the strategy, the line search, the tolerance. The sweep can carry the history as found and differentiate the converged equations with it held or followed, and what it returns is then the derivative of the model with that history, which is not the derivative of the run. How far the two are apart is measurable case by case (run again with a tighter tolerance or another strategy and see what moves) and is reported with the gradient, not hidden. Two cases are closer than they look: a multiplier whose augmentation has converged tightly is the Lagrange multiplier of the constraint, a function of the converged state, and can be treated as such; and an attachment made at an iterate that then converges without the node moving along the facet differs from one made at the converged state by the tolerance of the step.

### Order of work, and checks

| # | Piece | Checked against |
| --- | --- | --- |
| 1 | The anchors of a tied or sticky interface in the State (thread K2), read by the reverse sweep as found; the term's `adjoint_ready` lifted between events | The gradient of a grasp on `st_grasp_quad4` with respect to the penalty and the material, away from an event, against central differences of the run; and a statement of how the differences move when the attachment state changes within the step of the difference |
| 2 | The projection on the tape at the step of the event, for a tied anchor | A tied block whose anchor position matters to the output, against central differences that move the state of the event |
| 3 | The multipliers of the augmented constraints in the State, held as found | `bk_node_distance` and `bk_linear_constraint_set`, with the augmentation tolerance tightened until the differences stop moving |
| 4 | History arrays for a material, with one material that has an internal variable. Done on `main` for FEBio's `viscoelastic` (section 5), also at alpha_f below 1 | A relaxation test on one element against the closed form, then central differences through several time steps |

### Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| S11 | Where history lives | (a) In the State, as device arrays by term and name. (b) In the terms, with a copy per stored State made by the sweep | (a). It is what makes a step a function of the State, and it replaces the restart copies. (b) is less change today and repeats the restart mechanism on the device | Warp team, MJ |
| S12 | A gradient where the run depends on its iterates | (a) Refuse. (b) Return the derivative of the model with the history as found, and say with it that it is not the derivative of the run, with a measure of the difference where one was taken | (b) for sticky attachments and converged multipliers, since the uses are fits and designs where the event is not meant to move; (a) stays the default until a case has been measured | MJ, Steve |
| S13 | The anchor's own position | (a) A constant of the reverse sweep. (b) The projection on the tape of the event's step | (a) first, with the limit said; (b) when a design variable acts through where a suture or a clip takes hold | MJ |

## 15. A whole device run: gradients on the TPVR baseline (December 7, 2026)

The project 152 baseline (the TPVR frame crimped by tubes and deployed in the patient's vessel, three analysis steps) with the frame remeshed to 0.5 mm as the invariant beam (`tools/remesh_frame.py`, [beams.md](beams.md) section 13.7), run with `--preset febio_warp`. Outputs: the sum of |u| over each of the input's sets `VesselNodesOfInterestTop` and `VesselNodesOfInterestBottom` at the end of the run. Parameters: every `.material` array, among them the six constants of the vessel's HGO material (c, k1, k2, kappa, gamma, k; two domains share them, and their gradients are summed) and, on the input with a patch, the patch's E. The tool is `febio_warp.sensitivity.sweep` (`tools/gradient_sweep.py` from a checkout).

**The States must be roots.** With the input's `dtol` and `etol` of 0.01 the kept States are equilibria only to that relative tolerance, and an adjoint assumes they are roots. With both set to 1e-4 in every step the residual on the free rows is at most 4.3e-5 on the baseline and 5.2e-5 with the patch (max norm, at six States of the last step: every twentieth and the last). Both runs on the input's own grid with the time steppers removed (10 steps of 0.1, then 2 x 100 of 0.01), so that the differences below run on the same steps as the gradient:

| Run | `dtol`, `etol` | Time steps | Newton iterations | Forward | J top | J bottom |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.01 (the input's) | 210 | 785 | 1,377 s | 10.52219 | 25.87500 |
| Baseline | 1e-4 | 210 | 1,200 | 2,067 s | 10.52417 | 25.87855 |
| Patch (`project_152/pericardial_patch_location_1_stiffness_1.feb`, E = 1,100) | 1e-4 | 210 | 1,148 | 1,817 s | 10.42657 | 25.60310 |

The tighter tolerance costs half again the iterations and the forward time, and moves J by 2e-4 of itself. The runs were made with a script of the same procedure, which `tools/gradient_sweep.py` packages; the tool itself is checked on a small case (`tests/test_gradient_sweep.py`). Each reverse sweep (one per output, every parameter at once) took 388 s on the baseline and 359 s with the patch: about 1.8 s per State. A scouting run at the input's tolerance (214 States) put the States at 1.9 GB on the card, its peak at 5.7 GB and 97 % of a sweep step in the transpose solve (one P100; wall times on a shared machine).

**Against central differences of whole runs** at the same tolerance and grid (relative steps as given; both HGO domains move together):

| Parameter | Step | Output | Differences | Adjoint | Apart |
| --- | --- | --- | --- | --- | --- |
| c | 1e-3 | top | -2.2550e-2 | -2.2533e-2 | 0.07 % |
| c | 1e-3 | bottom | -2.9470e-2 | -2.9433e-2 | 0.13 % |
| k1 | 1e-3 | top | -8.0613e-5 | -8.0165e-5 | 0.6 % |
| k1 | 1e-3 | bottom | -8.4830e-5 | -8.4129e-5 | 0.8 % |

For the patch's E the differences do not settle (adjoint 4.45e-5 on top, -5.66e-5 on bottom):

| Step | Top: slope, apart | Bottom: slope, apart |
| --- | --- | --- |
| central, 1e-2 | 3.82e-5, -14 % | -5.30e-5, -6 % |
| forward, 1e-2 | 5.13e-5, +15 % | -5.50e-5, -3 % |
| backward, 1e-2 | 2.52e-5, -43 % | -5.09e-5, -10 % |
| forward, 2e-2 | 4.48e-5, +1 % | -5.61e-5, -1 % |
| backward, 5e-2 | 9.33e-5, +109 % | -5.13e-5, -9 % |

The patch's E moves J by only about 3e-4 at a step of 1e-2. Truncation does not explain the scatter, since it would shrink with the step. The count of pressing points of the vessel's interface differs between the unmoved run and the one at -1e-2 in 55 of the 211 States (8 points at most at -5e-2), and three points press at the end in one run and not in the other, so contact coming and going was the leading explanation. It is ruled out: with the pairing of the unmoved run held in every Newton iteration of each time step (the facet of each point of the vessel's interface, and no force at a point that did not press there, so that no point can enter contact; a held point whose gap opens still leaves it, which happened at 2 points at most per time step), the unmoved run is reproduced to 1e-12 in J and the differences at +-1e-2 are those of the free runs to a percent (top: central -15 %, forward +15 %, backward -45 % from the adjoint). The one-sided slopes themselves disagree (forward +15 %, backward -45 % at 1e-2 on top), which a smooth J(E) would not show at a step of 1 %, whatever the adjoint: J is not smooth in E near this state, or depends on the path of the iterates, through something the hold does not cover (the tubes' contact, which is free in the held runs; where the line search or the rotation cap acts; another interface). Repeated runs of the unmoved input agree to 1e-12 in J (four runs on three cards; the run whose States the adjoint used differs from them by 6.7e-6, iterations 1,148 against 1,109 to 1,126), but the moved inputs do not repeat on the GPU: a second run at +1e-2 differs from the first by 3e-6 in J on top (0.6 % of the move of J) and 5e-5 on bottom (8 %), and a second run at -1e-2 stopped at time 2.4 (no convergence in 50 reformations) where the first ran to the end. The paths of the three runs part at time 0.9, at the end of the crimp (37, 35 and 37 iterations; line-search steps that differ from the fourth digit); the rotation cap acts there and at 0.2, 14 times in each run, so it does not tell the runs apart. Differences of whole runs on this input therefore do not resolve E's effect from the scatter of the runs. The gradient for the patch's E is therefore not checked on this input (unresolved): on top the adjoint lies between the two one-sided slopes, on bottom beyond both (3 % from the forward one). Not yet done: the differences at +-1e-2 at a tighter tolerance, and the same parameter on a small input where differences converge with the step, which would separate the adjoint from the response. c and k1, whose J moves about 15 times (c) and 3 times (k1) more than E's at the steps used, are checked.

For c and k1 an offset of the adjoint's own run of the size seen on the patch input (7e-6 in J) is a few tenths of a percent of the difference, the size of what is apart. The invariant beam's state is a function of the nodal unknowns, not of the path (its note), so the beam brings no history of the iterates into the sweep; what depends on the path is only which iterates the line search and the rotation cap pass through, and the tolerance bounds where they end.

**What the gradients say.** Normalized sensitivities (p / J) dJ/dp at the baseline, top and bottom:

| Output | c | k1 | k2 | kappa | gamma | k |
| --- | --- | --- | --- | --- | --- | --- |
| top | -0.43 | -0.10 | -5e-6 | 1.51 | 6e-4 | -0.046 |
| bottom | -0.23 | -0.044 | -9e-7 | 0.85 | 3e-4 | -0.024 |

The baseline's kappa is 0.333, so close to 1/3 that the fiber term is nearly isotropic: the fiber invariant is then I1 / 3 whatever the fiber direction, so gamma acts only through 1 - 3 kappa = 0.001, and k2 only through the square of a small strain. The patch input has kappa 0.33 (1 - 3 kappa = 0.01), and gives the same order (c -0.41, k1 -0.105, kappa 1.65 on top) with gamma nine times larger (0.0055), which is that difference of kappa, not the patch. The patch's own E acts weakly by the adjoint (+0.0047 top, -0.0024 bottom), and that value is not confirmed by differences (above). Scaled by the spread the published study gave each constant (standard deviations of 49.6 % for c, 33 % for k1, 36 % for kappa, 26.7 % for gamma and 39.8 % for k2), the order for these outputs is kappa, c, k1, then gamma and k2 far below; k was not varied there. The scaling is only indicative for kappa: at 0.333 it cannot rise past 1/3, so a spread of 36 % about it is not one the material allows. The study is Maheshwari, Wu et al., arXiv 2601.05410; its spread is of its own distribution, whose mean of kappa is 0.0833.

**Against the published study.** Its ranking (Sobol indices; c, k1 and gamma lead for the 95th percentile of the first principal stress, c for the strains) is of other outputs: percentiles of stress and strain over the vessel, not the displacement of these two sets, and it varied kappa about a mean of 0.0833, where gamma and k2 act, not about the inputs' 0.333 (baseline) and 0.33 (patch). A ranking of displacements at the input's own constants is therefore not a check of it; it agrees in the sign of c and k1 (stiffer, less displacement) and in c being the strongest of the constants the study and this run both make act. Which files the study read its outputs from is not stated: a `node_data` log of these sets in FEBio 4.13.0 holds other nodes than the sets name, on inputs whose node ids do not run from 1 to N (question 37 of [open_questions.md](open_questions.md)); the outputs here are of the sets' own nodes.


## 16. Gradients with respect to a patch's template (December 16, 2026)

The patch planner's unknown is the flat template T that is cut and sewn to a 3D suture line ([patch_planning.md](patch_planning.md), section 6, X5). On the prestrain route the mesh is the planned surface and each tri3 `elastic-shell` element carries the prestrain gradient F0 that takes its template triangle to its surface triangle (`materials/template_prestrain.py`). FEBio reads F0 as an element map of `prestrain elastic` and has no gradient with respect to it or to the template; this is row A26 of [beyond_febio.md](beyond_febio.md).

### Equations

Per element, with S = [s1 s2 n] from the surface and T_e = [t1 t2 e3] from the template,

    F0 = S T_e^-1,        dF0 = -F0 dT_e T_e^-1,

and the material sees F Fp with Fp = (1 - ramp) I + ramp F0 (`materials/prestrain.py`). For an output J of a converged static state,

    dJ/dF0 = (direct) dJ/dF0 + lambda . dR/dF0,      K^T lambda = dJ/du,
    dJ/dT  = (dF0/dT)^T dJ/dF0,

the last by the reverse pass of the kernel that makes F0. The surface S does not depend on T: on the midsurface convention (December 15) it is the planned surface, and the mesh placed h / 2 from it is fixed data.

### As built

| Piece | Where | What it does |
| --- | --- | --- |
| F0 as a parameter | `BrickDomain.prestrain_as_parameter()` | `<part>.prestrain`, (E,) mat33d, copied into the geometry row at every update by a kernel on the tape. Asked for in Python; refused for geometry per integration point (a prestrain constraint) |
| The template as a parameter | `sensitivity/template.py`: `attach_template`, `TemplateParameter` | Holds T, the surface and the part's tri3 (from the term's connectivity), writes the term's F0 by the kernel of `materials/template_prestrain.py`, and checks on attaching that it gives the input's F0 map to round-off. Refuses a child with material axes: their frame is the template's, so its rotation would turn them and is not free; carrying the axes with the template is not built |
| dJ/dT | `template_gradient(system, template, state, dJ_du=None, stress_weights=None)` | One adjoint solve at `state`, the direct part of the stress measure given by its weights, then the kernel's reverse pass |
| A stress measure | `stress_measure`, `stress_measure_gradient` | J = sum_e mean_q A_e : sigma_eq, one weight tensor per element: the rim's meridional force (A_e = h m m^T / n_rim on the rim's elements) and the mean hoop stress are of this form. Its direct part, through F0 and the material constants, is taken by one reverse pass of the domain's update at that state, as `chord_tension_gradient` does for a truss |

The state differentiated is the one asked for (the last, or the one at 0 mmHg): these cases are static, hyperelastic and without history, so the adjoint at a converged state is the gradient of the whole ramp to it (an assumption; the central differences of whole runs check it).

Not built: FEBio's `element strain energy` as a measure. For `prestrain elastic` FEBio reports zero and this code writes what FEBio does, so the sum is zero; the child's energy at F Fp, which `materials/prestrain.py` defines, is past FEBio and would need its own name and a row, a decision for MJ and not a small kernel.

### Checks

Central differences of whole runs (for the cap also from its converged states), on CPU in float64, with F0 written into the input from the perturbed template (`template_prestrain_numpy`, `element_data_xml`), so the differences do not go through the code they check. In each stage the template's two translations and its rotation in its plane are free: they change F0 by F0 R^T, which leaves F0 F0^T and so an isotropic child's stress unchanged.

| Stage | Case | Outputs | Against (step) | Found | Tolerance |
| --- | --- | --- | --- | --- | --- |
| a | `tp_fold_scaled`: F0 not a rotation, every node held on both faces | The six stress components of each element | Differences in the 18 entries of F0 (h = 1e-6; the same with 1e-5) | 1.0e-10 of the largest entry of each output's row; the solution is held, so this is the direct part alone | 1e-7 relative |
| b | `tp_fold_free` | Three fixed random combinations of the 24 stored displacement components | The stored du/dT of `tests/data/tp_fold_free_template_cd.json` (h = 1e-5), all eight template coordinates | 2.8e-9, 7.6e-9 and 1.4e-8 of the largest entry (3.98, 2.24, 1.79); the stored differences agree among their steps to 1.1e-8 | 1e-6 of the largest |
| c | `tp_cyl_strip_30mmHg` | The mean hoop stress (0.135789 MPa); the sum of the displacement magnitudes (21.0504 mm) | Six smooth directions in T, whole runs, largest node move 1e-5 mm (stored), 1e-4 and 1e-6 | At 1e-4 mm the hoop stress to 1.3e-8 and the sum to 6.9e-8; at 1e-5 mm to 1.4e-6 and 7.4e-10; at 1e-6 mm to 2.6e-6 and 2.4e-9. The hoop stress's worst is along smooth5, where its derivative is smallest (1.3e-4, against 1.7e-3 to 8.3e-3); relative to the largest it is 4e-8. The error falls as the step grows: round-off over h | 1e-5 relative |
| d | `tp_cap_mid_excess_penalty` at 30 mmHg | Apex displacement (0.706658 mm); rim force N (0.0207794 N/mm) | The uniform scale and four smooth directions: whole runs, largest node move 2e-6 mm (stored), 4e-6 and 1e-6; and from the converged state (`equilibrate`), 1e-5 mm (stored) and 1e-4 | Whole runs: apex to 2.2e-9 at all three steps; N to 2.4e-6 (smooth1 at 2e-6 mm, where its derivative is 2.9e-4 against 0.36 along the scale: 1.9e-9 of the largest), 2.6e-7 elsewhere. From the state: apex to 4.2e-8, N to 4.4e-7 (smooth1), 4.7e-8 elsewhere | 1e-5 relative |
| d | The same at 0 mmHg (time 1) | Apex (0.0490619 mm); N (-0.00606922 N/mm) | The same | Whole runs: irregular in the step, apex from 2.5e-9 to 2.3e-5 (smooth4 at 4e-6 mm; the scale 6.2e-6 and 8.2e-6 at 2e-6 and 4e-6 mm, 2.5e-9 at 1e-6) and N from 8.2e-9 to 1.4e-5 (smooth4 at 4e-6 mm; smooth1 1.0e-5, the scale 7.5e-6). From the state: apex and N to 4.2e-9 at 1e-5 mm, to 1.7e-7 at 1e-4 mm | Reported against 1e-4: passes; from the state, against 1e-6 of the largest |

In every stage the rigid directions give, by the adjoint, at most 1e-14 of the largest directional derivative of the same output (round-off), and by the differences at most 4e-8 of it (their noise). The break check was done by hand: with F0 transposed where it is copied into the geometry (`_prestrain_copy_kernel`), every gradient test of `tests/test_template_gradient.py` fails (19 failed checks, stages a to d and the tape), and the two that are not gradient tests pass. The test of stage b keeps a standing assertion of its own: with dJ/dF0 transposed before the kernel from T to F0, it misses the stored target by 3.4 to 4.2 percent of its largest entry. The differences are stored, with their directions and the check steps, in `tests/data/tp_cyl_strip_30mmHg_template_cd.json` and `tests/data/tp_cap_mid_excess_penalty_template_cd.json`, made by `tools/template_gradient_targets.py`, which also prints this table; the tests recompute two or three directions of each, on CPU and on a GPU, with tolerances relative to the output's largest stored directional derivative.

**The state at 0 mmHg: noise, not a kink.** Differences of whole runs at 0 mmHg are irregular in the step (above): the adjoint matches the smallest step to 1e-8 and misses others by up to 2.3e-5, with no order in h. Three readings tell it apart. (1) Along the scale and smooth4, J at nine points from -4e-6 to +4e-6 mm departs from a quadratic by about 1e-11 mm in the apex (2e-10 of it) and 1e-13 N/mm in N, scattered in sign with no V at zero; at 30 mmHg the same fit leaves 1e-16, round-off. (2) Taken from the converged state, with each perturbed input solved by `equilibrate` from the unperturbed run's state at time 1, the differences agree with the adjoint to 4.2e-9 at 1e-5 mm, and the misfit grows as h squared beyond (smooth2's apex: 1.5e-9, 1.7e-7, 1.7e-5 at 1e-5, 1e-4, 1e-3 mm), so the gradient is that of a smooth function. (3) A tighter Newton tolerance changes nothing: with `dtol` 1e-13 and `etol` 1e-24 the run takes the same iterations (19 at time 1, 109 in all) and reaches the same state to the last digit. The noise is therefore in where the first solve from the flat template lands, at about 1e-11 mm, which differences at steps of a few 1e-6 mm divide by h; it was not traced further. It is gone by 30 mmHg. The 0 mmHg state should be read as a reported quantity, not carry an objective (Fable's reading, December 17).

**The signs of stage d.** Per unit of the template's scale (T = scale T_iso, at scale 1.02):

| State | d(apex)/d(scale) | d(N)/d(scale) |
| --- | --- | --- |
| 30 mmHg | +19.61 mm | -0.3646 N/mm |
| 0 mmHg | +21.56 mm | -0.1272 N/mm |

More template lifts the apex and lowers the rim force, as cases 1 and 2 of December 15 show: their secants over the two percent from scale 1 to 1.02 are +25.5 mm for the apex at 0 mmHg (-0.461 to +0.049 mm) and -0.408 N/mm for N at 30 mmHg (0.02895 to 0.02078 N/mm), the same signs and sizes as the tangents at 1.02.

**The cap's whole runs are fragile from the flat start.** Each run starts at 0 mmHg from the template's prestrain alone, a first solve of 19 Newton iterations; the steps after it take 3 each. With the template moved by 1e-4 mm along the uniform scale, or along some smooth directions, that first solve ends in a negative Jacobian or does not converge (and in a one-step input already at a scale of 1 + 2e-6), as FEBio's does from the flat start at a scale of 1.03 ([patch_planning.md](patch_planning.md), X3). So the cap's whole-run differences move no node by more than 4e-6 mm, and its differences at larger steps are taken from the converged state. An optimisation of the template on the cap will need a loading path for the prestrain, or a start from the converged state of the template before (`equilibrate`); that is among the cap's open items (D4 of the handoff), not built here.
