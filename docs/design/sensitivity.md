# Sensitivity: gradients of a solution, and what is refused

Derivatives of a run's outputs with respect to its parameters: the adjoint through one equilibrium,
the reverse and forward sweeps over a run, the check of a tangent, a fit with the Jacobian, and the
gradient with respect to a patch's template. FEBio has none of these, so the design is this code's
own. It leans on [run_path.md](run_path.md) (the `Term` contract), [steps.md](steps.md),
[dynamics.md](dynamics.md) and [linear_solve.md](linear_solve.md). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **One equilibrium:** `parameter_gradient` (`sensitivity/adjoint.py`): dJ/dp for every parameter
  array at a converged static state, for one transpose solve and one reverse pass of the residual.
  `solve_on_tape` puts that solve on a `wp.Tape` as one step.
- **A run:** `run_gradient` (`sensitivity/over_steps.py`) sweeps the kept States from last to first,
  through dynamic and static steps, material history (section 7) and `relative` conditions.
- **Many outputs, few parameters:** the forward sweep (`sensitivity/forward.py`, section 11).
- **Held:** what a run decided and is not differentiable (decision S3). The gradient is that of the
  path the run took.
- **Every term gives its exact tangent**, whatever Newton uses (section 4), checked on whole models
  (section 12).
- **What each piece has, and what is refused,** is section 3. A refusal raises
  `NotImplementedError` with the reason and, where there is one, what to use instead; States that
  lack what a sweep needs (a missing state, no `u_alpha`) raise `ValueError`.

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

At a converged state R(u, p) = 0, R = F_external - F_internal, K = -dR/du:

    dJ/dp = lambda . dR/dp,        K^T lambda = dJ/du.

Constrained rows of K are identity and their right-hand side is masked. Step n solves
R_n(u_n; s_{n-1}, p) = 0, s = (u, v, a), with FEBio's update of v and a
(`FESolidSolver2::UpdateKinematics`; `analysis/dynamics.py`, `_kinematics`). From the last state:

    g_n            = dJ/du_n as accumulated, plus what v_n and a_n pass to u_n
    K_n^T lambda_n = g_n
    dJ/dp         += lambda_n . dR_n/dp
    dJ/ds_{n-1}   += lambda_n . dR_n/ds_{n-1}, and what v_n and a_n pass back

K_n is the exact tangent of the step, with mass, damping and the contact tangent at the converged
pairs. The last two lines are one reverse pass of a `wp.Tape` over the step's forward kernels
(kinematics, every term's `update` and `residual`, inertial and damping forces), seeded with
lambda_n and the sensitivities of v_n and a_n. `linearize` is never taped. An output may read any
kept State. Each state's exact tangent is factored anew, since Newton's factors are of its last
iterate; cuDSS's transpose mode gave no gain
([record](../../findings/2026-12-20_cudss-transpose-adjoint.md)). An entry that takes one State works
in the analysis step of that State (`State.step`) and puts the caller's step back.

`equilibrium_gradient` treats a dynamic state at rest as a static equilibrium: one solve with the
static stiffness. `parameter_gradient` refuses it: the step's tangent has the mass, and its
gradient would be wrong. `check_parameter_gradients` (`sensitivity/check.py`) compares the adjoint, or the sweep,
with central differences of whole runs for every scalar parameter; `check_equilibrium_gradients`
differences the equilibrium solved again from a kept State (`equilibrate`), anchors held, against
`parameter_gradient`, or `equilibrium_gradient` at a settled State of a dynamic step.

## 3. What each piece has

"Adjoint" is `parameter_gradient` and `run_gradient`; "forward" is section 11. Parameters are the
arrays of `System.parameters()`, keyed `<term key>.<name>`.

| Piece | Parameters with a gradient | Refused, or no gradient |
| --- | --- | --- |
| Solids and shells (`brick_domain.py`, `fem_domain.py`, `three_field_domain.py`) | `material` (the input's values, section 8); `prestrain` (F0) on request (section 16) | No density (the mass is a constant). Refused: the three-field solid with `laugon` 1 (multipliers from every augmentation); alpha_f = 1/2 with FEBio's midpoint stress correction, not in the tangent |
| Materials with history (`viscoelastic`; uniaxial laws of trusses; the invariant beam with a `law`) | As their domain, by the two sweeps only (section 7) | The adjoint or forward sensitivity of one state; States across a restart (D9 of restart.md) |
| Trusses | `material`, `area`, `rest_length`, `reference_position`; mass and body force follow the area | At the slack corner the gradient is of the run's side; the smooth law exists for this ([trusses_and_springs.md](trusses_and_springs.md), C9) |
| Springs | `<set>.material`, `<set>.rest_length` | As trusses at a corner |
| `linear-beam`, fiber beam | None | Refused: point rotations composed from the iterates ([beams.md](beams.md), section 6) |
| Invariant beam | `section`, `reference_position`, `release_factor`, `wire_radius`, `law`; mass and body force follow the `section` | With a `law`, the sweeps only. `reference_position` is the node's position at zero displacement: L0, the frame and the mass stay as built, so it is no shape gradient. `wire_radius`: static, no body force on the part |
| Prestrain constraints | As the part, with the converged prestrain held fixed | Its fixed-point dependence on p is left out (`constraints/prestrain.py`) |
| Loads | `pressure` (a map's `values`), traction `traction` and `scale`, body `force`, nodal load `scale`, mass damping `C` | Mass damping acting in a static step after a dynamic one (it reads the velocity left) |
| Prescribed conditions | `normal displacement` `scale`, adjoint only ([constraints.md](constraints.md), section 4) | Other prescribed values are constants |
| Contact potential, edge-to-surface, edge sliding | `kc`; edge sliding `penalty`, `radius` | The potential of 4.13.0 (`febio-4.13`) with pairs in contact: refused, its current weights are not differentiated ([contact_in_run.md](contact_in_run.md), K7) |
| Tied node on facet, `sticky` (`contact/anchored.py`) | `penalty`, adjoint only, anchors held (section 14) | Tied with `offset_shells`; a State without its restart record |
| Edge-to-surface sliding contact | `penalty`, adjoint only, pairing held | Friction |
| `sliding-elastic` against a rigid surface | `penalty` | Augmented ([shape_enforcement.md](shape_enforcement.md), section 8) |
| Two-body `sliding-elastic` (`sliding_pair.py`) | None | Refused: no exact tangent is built |
| `tied-elastic` | None | Refused: its exact linearization is the derivative, but its anchors are not held per State |
| `slide-line`, rigid wall, rigid cylinder | `penalty`; cylinder `radius`, `offset` | Augmented `slide-line` |
| `node distance`, `linear constraint` set | `penalty`; `node distance` `target` | Augmented forms ([constraints.md](constraints.md), section 8.5); a later `relative` `node distance` |
| Rigid bodies with unknowns, `rigid lock`, rigid revolute joint, a linear constraint table | None | Refused: dependent entries are not reduced ([rigid_bodies.md](rigid_bodies.md), section 8); a `rigid` condition of a later step. A rigid part kept as geometry (fixed or moved by the input) adds nothing and is not refused |

The forward sweep refuses every term with `adjoint_ready` False (so all the held terms),
prescribed-condition parameters, a three-field solid with `laugon` 1, and a `relative` or `rigid`
condition of a later step on components that were free before it
(`tests/test_gradient_refusals.py`).
`solve_on_tape` refuses a run whose last step is dynamic, and `parameter_gradient` a State of a
dynamic step. A `sticky` interface with AUGLAG is not
refused by the adjoint: its multipliers are restored with the anchors and held, and no test checks
that gradient.

## 4. Tangents that are not derivatives

Newton needs only a direction, so FEBio may use a tangent that is not the derivative of its
residual; the adjoint needs the derivative. Each such term that is not refused gives both through
`linearize(exact=...)` (G5); a refused term may have FEBio's tangent only. With FEBio's symmetrized pressure stiffness the adjoint and the
forward columns are wrong, which `tests/test_run_path_pressure.py` and
`tests/test_forward_sensitivity.py` assert.

| Term | FEBio's tangent | Where |
| --- | --- | --- |
| `pressure`, `symmetric_stiffness` 1 | Symmetrized | `loads/pressure.py` |
| `isotropic Lee-Sacks`, `tangent_scale` | `c0` scaled in the tangent only | [deviations.md](deviations.md), row 3 |
| `mass damping` | 4.13.0: C/dt; develop `95263fa`: the derivative in a dynamic step | [deviations.md](deviations.md), row 1 |
| `contact potential`, 4.13.0's form | Current-configuration weights not differentiated | [contact_in_run.md](contact_in_run.md), K7 |
| `slide-line` | 4.13.0: the derivative only inside a segment; develop `e71ed38`: the derivative | [deviations.md](deviations.md), row 8a |
| `edge-to-surface sliding contact` | Weights held | [contact.md](contact.md), "Gradients (stage E-G)" |
| Rigid wall | Leaves out the squared length of a normal not of unit length | `constraints/rigid_wall.py` |
| Augmented `node distance` | Leaves out the multiplier's part | `constraints/node_distance.py` |
| Surface traction | None | `loads/traction.py` |
| Three-field solid, alpha_f below 1 | Dilatational part with alpha_f squared | `tests/test_alpha_f.py` |
| `elastic-shell`, alpha_f below 1 | Shape gradients at the end of the step | `elements/brick_domain.py` |
| `tied-elastic`, `symmetric_stiffness` 1 (FEBio's default) | Its second part replaced by the symmetric part | `contact/tied_elastic.py` |
| Two-body `sliding-elastic` | Leaves out how nu and the projection turn (refused) | `contact/sliding_pair.py` |
| Tied with `offset_shells` | Leaves out how the facet normal turns (refused) | `contact/anchored.py` |
| `rigid lock`, revolute joint | `FERigidLock::StiffnessMatrix`, arms at time t (refused) | `constraints/rigid_lock.py` |
| Rigid arm of a body's nodes | Leaves out how the arm turns (refused) | `constraints/rigid_system.py` |
| `tied-elastic`, two-body `sliding-elastic`, rigid joints | The lower triangle of a nonsymmetric block, as MKL Pardiso stores it | the three terms |

`sliding-elastic` against a rigid surface uses the exact tangent for Newton too
([deviations.md](deviations.md), row 8b); FEBio's `linear-truss` stiffness is the derivative.

## 5. The reverse sweep as built

- **Steps.** Each State carries its analysis step, and the sweep sets the system to it. A static
  state reads nothing of the one before but history. A dynamic step after a static one starts at
  rest. A static step after a dynamic one holds FEBio's predictor of v and a (its own beta and
  gamma), and what later states pass to them goes back through its transpose. Refused there: mass
  damping acting in the static step ([steps.md](steps.md), section 13).
- **Initial accelerations.** M a_0 = F(0, p) holds at time zero of the first step only
  (`FESolidSolver2::Init`): a list that begins there (`begins_the_run`) ends with a mass solve and a
  reverse pass of the external forces and the mass; also for a load of value 0 under a curve not 0
  at time zero.
- **From a saved State**, `[start, *states]`, the derivative leaves out what p did before. Where the
  rest depends on the start (`start_matters`: not inside a static step), both sweeps require
  `start_fixed=True`, since FEBio's fitting runs the whole model (`FEOptimizeData::FESolve`), and
  refuse a list without its start. States read from files carry no `State.follows`: there such
  a list passes, its first State held. The sweep command has no `start_fixed`.
- **alpha_f below 1.** The configuration alpha_f u_n + (1 - alpha_f) u_{n-1} and the damping
  velocity are formed on the step's tape, so they pass back ([dynamics.md](dynamics.md), section
  12). Refused: alpha_f = 1/2 with the midpoint correction; a State without `u_alpha`.
- **`relative` conditions of a later step** hold their components at o + f(t), o the displacement
  where step s starts. The sweep sums dJ/du_n at those components over step s and adds the sum to
  the start state. The adjoint of one state refuses such a run. Refused: States that start inside
  such a step; any `rigid` condition declared in a later step.
- **Every state, in order**, each computed from the one before (`check_order`), else `ValueError`. With
  history, each State must start from the array the State before it ended with (`_check_history_passes`). D9 of restart.md: States
  that span a restart or came from a file are refused (`NotImplementedError`): a continued run restores
  history by value. The forward sweep shares the check ([restart.md](restart.md), R12).
- A static run without history goes to `parameter_gradient`; `run_gradient` refuses it.
- Every kept State is stored on the device; no checkpointing (S7).

## 6. Decision points

| Id | Question | Decision | Decides |
| --- | --- | --- | --- |
| S1 | How a run is differentiated | Adjoint per converged step; Newton iterations not recorded, so cost does not grow with them | Warp team |
| S2 | Exact tangents | Every term returns its derivative on `linearize(exact=True)`, checked per term | Steve, Jeff |
| S3 | What is not differentiable | Held as converged: contact pairs, a law's side of a corner, step sizes, the line-search and quasi-Newton path, anchors, the prestrain of a prestrain constraint (each State's own) | Warp team, Steve |
| S4 | Which parameters | Every device array a term lists (section 3). Open: node coordinates of solids, shells and beams, densities of solids and shells, other prescribed values | MJ, team |
| S5 | Parameter names | FEBio's, as its optimization module writes them. Not built | Steve |
| S6 | Checking without FEBio | Differences of this code and closed forms, in tests. Not done: differences of FEBio runs; the suite's `op` problems, which need FEBio's Levenberg-Marquardt library | Steve, Warp team |
| S7 | Storage | Every converged State; checkpoint when they no longer fit | Warp team |
| S8 | Precision | Double, both ways | Warp team |
| S9 | A port for other tools | The adjoint is the sensitivity to a nodal force (`loads/nodal_load.py`). A Newton `step` wrapper is not built | Warp and Newton teams |
| S10 | Tangents by differentiation | Hand-written for Newton; the tape checks them (section 12) | Steve, Jeff, Warp team |
| S11 | Where history lives | The domain keeps committed and trial arrays; each State holds the pair (`State.history`); anchors in the restart record | Warp team, MJ |
| S12 | Gradients that depend on the iterates | Sticky anchors: the model's derivative with the anchors found, said so. Augmented multipliers: refused, but for a sticky interface's, which are restored and held | MJ, Steve |
| S13 | An anchor's position | A constant; its projection on the tape is not built | MJ |
| F1 | Forming dR/dp dp | Central difference of the residual at the state (`stencil` 2 or 4), exact where R is linear in p. Warp differentiates kernels in reverse only, by our reading | Warp team |
| F2 | Which terms are differenced | All by default; `local=True` the direction's own terms, wrong where another reads the array (a truss area under a body force) | MJ, Warp team |
| F3 | Step of the difference | `rel_step` 1e-5 of the values moved, the array's scale below 1e-9 of its largest; or `steps` | MJ |
| F4 | Columns per call | At most 256 (`batch`); split directions past memory | Warp team |
| F5 | Several right-hand sides | `Factors.back_solve_many` | MJ |
| F6 | Interface | Section 11's functions. Open: outputs of v and a | MJ |
| F7 | A parameter's reach | Optional `Term.parameter_entries`; `share=True`; must be complete | MJ, Warp team |
| G1 | Where grouping lives | `assembly/coloring.py` | MJ |
| G2 | Whole-model and per-term tangent checks | Both | Steve, Jeff, MJ |
| G3 | Tangents from the tape | A comparison only; not a solve's tangent nor the columns of section 11 | Warp team, MJ |
| G4 | Per-element solid parameters | None yet | MJ |
| G5 | FEBio's tangent or the derivative | Both per term; Newton's default per case ([deviations.md](deviations.md), section 0) | MJ, Steve |
| H1 | A fit in the package | A plain Levenberg-Marquardt (`sensitivity/fit.py`); SciPy is not a dependency | MJ |
| H2 | A fit input | FEBio's optimization input; waits on S5 | Steve, MJ |
| H3 | Targets other than the model's shape | Not built | MJ |

## 7. Through material history

A part with history at its integration points ([materials.md](materials.md), "History at the
integration points") ends each step with q_n = Q_n(u_n; q_{n-1}, p), and its residual reads
q_{n-1}. With q_bar the sensitivity of J to the history in hand (Michaleris, Tortorelli and Vidal
1994, [doi:10.1002/nme.1620371408](https://doi.org/10.1002/nme.1620371408)):

    g_n          = (as in section 2) + (dQ_n/du_n)^T q_bar_n
    K_n^T lam_n  = g_n
    dJ/dp       += lam_n . dR_n/dp + q_bar_n . dQ_n/dp
    q_bar_{n-1}  = dJ/dq_{n-1} + (dR_n/dq_{n-1})^T lam_n + (dQ_n/dq_{n-1})^T q_bar_n

K_n holds the consistent tangent. The step's tape is run backward twice, seeded with q_bar_n at
the trial history, then with lam_n at the residual; q_bar is read from the array the step started
from, which the State before ended with. Static steps pass q_bar on; outputs may read the final
history (`dJ_dq`).

The forward sweep carries dq_n by differences, as it forms dR/dp dp, one direction at a time over
the whole residual. At a switch of a law (a superelastic point holding on a plateau) a two-sided
difference averages two branches, so a difference that looks like a kink is tried at twice the
step, and `run_sensitivity` then refuses and names `run_gradient`, which replays one branch.

Not built: outputs of a history part's stress in `output_jacobian`; the initial history as a
parameter.

## 8. Parameters

A parameter is a device array in a term's `parameters()`; the tape gives its gradient with no code
per parameter (`contact/enforcement.py` gives `residual_parameter_vjp` in closed form). A prescribed
condition's parameter moves u_p: with R_f(u_f, u_p) = 0, dJ/du_p = (direct) + lambda . dR/du_p from
the same reverse pass. An output that reads parameters directly needs its direct part:
`chord_tension_gradient` (`sensitivity/chord_tension.py`) and `stress_measure_gradient` add it;
`output_jacobian` has it by its difference.

The gradient to a parameter on a load curve is with respect to the value of the input: the array
holds that value, and the curve value of each time is a factor beside it on the tape. So a dynamic
run, or one with history, weighs the part of each time step with the curve value of that step, and
a static gradient without history is zero where the curve ends at zero. A value written to the
array is a value of the input: the next update multiplies it by the curve. The curve itself has no
gradient. Where an input holds 1 and its curve the value, the parameter is the multiplier: its
gradient, ranges and bounds are those of 1. The value in use is `live`; `param_values(time)` is not
an argument for `set_parameters`.

## 9. Reserved

- **Gradients through a change of contact pairs**, piecewise constant in u.
- **Shape gradients**: node coordinates of solids, shells and beams. The `reference_position` of a
  truss or an invariant beam moves its zero of displacement only (a truss has `rest_length` beside
  it); a template through F0 is a parameter.
- **Gradients with respect to step sizes** the time stepper chose.
- **Single-precision reverse passes.**

## 10. What FEBio has, by our reading

FEBio at `e4df3f8` (4.13.0) has no derivative of a solution. It has forward-mode dual numbers
(`FECore/ad.h`, `ad2.h`) used locally, for `neo-Hookean AD` and `Mooney-Rivlin AD`. Parameter
identification is `FEBioOpt` (`FELMOptimizeMethod`): Levenberg-Marquardt with a Jacobian by
differences of whole runs, used by the suite's eleven `op` problems. `FEBioTest`'s tangent
diagnostic compares one element's stiffness with differences of its force. The register rows are
A7, A13, A14 and A26 of [beyond_febio.md](beyond_febio.md).

## 11. Forward sensitivities

A fit of a shape needs thousands of outputs against tens to hundreds of parameters: the Jacobian
of a Gauss-Newton or Levenberg-Marquardt step. At a static state, per direction dp,

    K du = dR/dp dp,

all columns on one factorization. Through a dynamic run:

    K_n du_n = dR_n/dp dp - M dam0 - C M dv0
    (dv_n, da_n) = the update applied to (du_n, du_{n-1}, dv_{n-1}, da_{n-1})

dv0, dam0 being what the update gives from ds_{n-1} with du_n = 0; dR_n/dp includes the inertial
and damping forces where mass or C follow the direction. At time zero with a load,
M da_0 = d(F - M a_0)/dp dp.

| Function | Returns |
| --- | --- |
| `parameter_sensitivity(system, state, directions)` | du at a static state, (directions, entries, 3) |
| `run_sensitivity(system, states, directions, at)` | The same through a run |
| `displacement_jacobian(system, states, directions, entries, at)` | (3 x entries, directions) |
| `output_jacobian(system, states, directions, output, at)` | (outputs, directions), the output differenced along (du, dp), so its direct part is in it |
| `unit_directions(system, parameters, entries)` | One direction per scalar |

The right-hand sides go to the solver together (`Factors.back_solve_many`). With `share`,
directions over a per-element array whose stated entries share no free entry are moved in one
evaluation (`disjoint_groups`; Curtis, Powell and Reid 1974): chords meeting at a fixed papillary
tip share, chords meeting at a free junction do not.

**Refused:** besides what section 3 says of it, alpha_f below 1, a static step after a dynamic one, dependent
entries, States across a restart; `parameter_sensitivity` at a dynamic state or with history.

**Cost.** Per state the reverse sweep costs a factorization, one substitution and one tape pass for
one output against all parameters; the forward sweep a factorization, k substitutions and 2k
residual evaluations (fewer with `share`) for all displacements against k directions. The forward
sweep wins when k is well below the number of outputs; for one scalar the reverse one does. On the
mitral closure 100 directions cost 1.2 to 1.6 reverse sweeps
([record](../../findings/2026-11-30_forward-sweep-cost-closure.md)).

**Not built:** reuse of Newton's factors; sharing across arrays; outputs of v or a; second
derivatives.

## 12. Reach and coloring, as a shared tool

Two perturbations that change no residual entry in common can be made in one evaluation (Curtis,
Powell and Reid 1974). `assembly/coloring.py` groups them (`disjoint_groups`) by their reach: for a
per-element parameter, `Term.parameter_entries` (section 11); for an unknown, its column of the
tangent's pattern.

**The tangent against the derivative.** `check_tangent(system, state, before)` moves entries in
groups that share no row of the pattern, reads -dR/du block by block and compares it with the
assembled tangent: six evaluations per group, whatever the model's size. In a dynamic step v and a
follow u by FEBio's update, so mass and damping are checked too. It finds the cases of section 4.
`tools/check_tangent.py` runs it on any input; run it when adding a term or changing a tangent.

**By the tape.** `tangent_by_tape` seeds reverse passes of a `wp.Tape` over the forward kernels
with groups of rows: three passes per group, no step. It agrees with the assembled exact tangent to
round-off on every term tried (S10). The tape sees only what is recorded: with FEBio's contact
potential the weights are computed outside the kernels, so the tape reproduces FEBio's tangent
while differences show it is not the derivative. Differences stay the judge.

**Limits.** A coupling missing from the pattern fails the check in another block of its group. A
term that chooses in `update` (contact pairs) keeps its choices only while the step does not change
them.

## 13. A fit with the Jacobian

`levenberg_marquardt` (`sensitivity/fit.py`) solves (J^T J + mu diag(J^T J)) d = -J^T r, keeps a
step that lowers the misfit and adjusts mu (Levenberg 1944, Marquardt 1963). A zero column leaves its
parameter still; bounds cut a step back; `max_evaluations` ends a fit. An iteration is one run and
one forward sweep, where FEBio's module runs once more per parameter.
`tests/test_fit_with_jacobian.py` recovers four chord rest lengths of a shell patch in fewer runs
than a gradient fit or differences of runs. `examples/valve/fit_chord_lengths.py` fits the 100
chords of the mitral closure; it has not been run to its end.

## 14. Gradients through history

History is what a term keeps from one converged state to the next; the adjoint linearizes a term at
a kept State only with that State's history. Three kinds: a function of earlier converged states
(material variables, a `relative` offset, the velocity a static step keeps), carried by the sweeps;
an event at a converged state (a tied anchor, an edge-to-surface pairing), held; a function of the
iterates (sticky attachment, augmented multipliers, beam rotations), whose result depends on the
Newton path, so a gradient can only be of the model with that history held (S12): sticky anchors
and a sticky interface's multipliers are held, the others refused.

**Anchors held.** A kept State carries its anchors in its restart record. `hold_history`
(`sensitivity/adjoint.py`) gives them back to the term before it linearizes at that State, and
again after `update`, where a sticky interface would test attachment and release anew. The term's
`adjoint_ready` stays False, and a State without its record is refused. A tied anchor is placed in
the undeformed mesh, so its gradient is the derivative of the run. A sticky anchor is placed where a
node met the surface, which moves with the parameter, at an iterate
([deviations.md](deviations.md), row 8e): its gradient is of the model with the grasp as found.
`tests/test_gradients_through_anchors.py` holds both against differences of the equilibrium from the
kept State, and the sticky distance from differences of the run as a band. Near an event no
difference means anything.

## 15. A whole device run: the gradient sweep tool

`python -m febio_warp.sensitivity.sweep` (`tools/gradient_sweep.py`) runs an input with its States
kept, checks the free-row residual at some States, and runs one reverse sweep per output, the sum of
|u| over a node set at the end; its `fd` mode runs the moved inputs for differences. An adjoint
assumes the States are roots, so `--tol` sets `dtol` and `etol` of every step, and the time
steppers are removed so differences run on the same steps. On the baseline of model repository
project 152 the input's tolerance gave no roots, and at 1e-4 the gradients of the vessel's
constants agreed with differences of runs
([record](../../findings/2026-12-07_gradients-project-152.md)).

## 16. Gradients with respect to a patch's template

The patch planner's unknown is the flat template T sewn to a 3D suture line
([patch_planning.md](patch_planning.md), section 6, X5). Each tri3 `elastic-shell` element of the
planned surface carries the F0 that takes its template triangle to its surface triangle
(`materials/template_prestrain.py`); FEBio reads F0 as a map of `prestrain elastic` and has no
gradient for it (A26 of [beyond_febio.md](beyond_febio.md)). With S = [s1 s2 n] and
T_e = [t1 t2 e3]:

    F0 = S T_e^-1,                dF0 = -F0 dT_e T_e^-1,
    dJ/dF0 = (direct) + lambda . dR/dF0,    K^T lambda = dJ/du,
    dJ/dT  = (dF0/dT)^T dJ/dF0,

the last by the reverse pass of the kernel that makes F0. S and the mesh are fixed data.

| Piece | What it does |
| --- | --- |
| `BrickDomain.prestrain_as_parameter()` | `<part>.prestrain` on the tape; refused for a prestrain constraint |
| `attach_template`, `TemplateParameter` (`sensitivity/template.py`) | Holds T, writes F0, checks it against the input's map. Refused: a child with material axes |
| `template_gradient` | One adjoint solve, the direct stress part, the kernel's reverse pass |
| `stress_measure`, `stress_measure_gradient` | J = sum_e mean_q A_e : sigma_eq (rim force, mean hoop stress) |

The cases are static, hyperelastic and without history, so the adjoint at a converged state is the
gradient of the ramp to it. A rigid motion of the template in its plane leaves an isotropic child's
stress unchanged, so the gradient along `rigid_directions` is zero. `tests/test_template_gradient.py`
holds stages a to d against stored differences of whole runs (`tools/template_gradient_targets.py`).
At 0 mmHg the cap's whole-run differences scatter by about 1e-11 mm in where the first solve lands,
while differences from the converged state agree; that state is a reported quantity, not an
objective. The cap's runs from the flat start fail at template moves of 1e-4 mm, so an optimisation
on it needs a loading path for the prestrain or a start from a converged state. Not built: an
energy measure (FEBio reports zero strain energy for `prestrain elastic`), fiber axes carried with
the template.

## 17. Standing measurements

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| Reverse sweep through a valve's closure against differences of runs | Asserted by `tests/test_valve_gradient.py` (section 18) | The open mitral closure and a small valve | | | | |
| The input's `dtol` 1e-3 against 1e-9, same 248 steps | Soft contact area at the end: within 2e-4 per parameter set (norm), the pressure 1.3e-3. Not general: on the test's 408 steps its p dJ/dp in the pressure is 4.0 at 1e-3 and 7.4 at 1e-8, and 12.5 with the steps halved | Project 134 closure, 2026-11-29; the 408 steps 2026-12-22 | Quadro RTX 8000, shared | Second case: Warp 1.20.1, cuDSS 1.0.0.35 | Second case: `4f5dccc9` | |
| `check_tangent` at size | 504 evaluations for 86,400; exact to 2.8e-9, tape to 6e-16 | Project 134 closure, 2026-11-30 | Quadro RTX 8000, shared | not recorded | not recorded | |
| Forward sweep, 100 directions | 1.2 to 1.6 reverse sweeps | The same, 2026-11-30 | Quadro RTX 8000, shared | cuDSS 0.8.0.10 | not recorded | [record](../../findings/2026-11-30_forward-sweep-cost-closure.md) |
| Device run gradient | `c`, `k1` within 0.8 % | Project 152, 2026-12-07 | GPU, shared | not recorded | not recorded | [record](../../findings/2026-12-07_gradients-project-152.md) |

## 18. Tests

| File | Holds |
| --- | --- |
| `test_run_path_pressure.py` | Adjoint against a closed form and differences; `solve_on_tape`; Newton's tangent wrong |
| `test_sensitivity_over_steps.py` | Reverse sweep against differences of runs; refusals |
| `test_valve_gradient.py` | `run_gradient` through the closing of a valve (chords, pressure, mass damping, self-contact) against differences of runs: a small valve, and the open mitral closure (`all` tier, cuDSS). |
| `test_gradient_from_a_start.py`, `test_static_after_dynamic.py`, `test_alpha_f.py`, `test_relative_gradient.py` | Section 5 |
| `test_history_adjoint.py`, `test_truss_history.py` | Section 7; D9 of restart.md |
| `test_gradients_through_anchors.py`, `test_edge_to_surface_sliding.py` | Section 14 |
| `test_forward_sensitivity.py` | Section 11 |
| `test_gradient_at_its_step.py` | Section 2: a State of an earlier analysis step |
| `test_gradient_refusals.py` | Section 3: what `solve_on_tape`, `parameter_gradient` and both sweeps refuse |
| `test_scheduled_material_gradients.py` | Section 8, a material parameter on a load curve |
| `test_tangent_coloring.py` | Sections 4 and 12 |
| `test_fit_with_jacobian.py`, `test_gradient_sweep.py`, `test_template_gradient.py` | Sections 13, 15, 16 |
| `test_truss_gradient_table.py`, `test_truss_design_gradients.py`, `test_spring_outputs_and_gradients.py`, `test_finesse_gradients.py` | Trusses, springs, shape enforcement ([trusses_and_springs.md](trusses_and_springs.md), section 13) |
