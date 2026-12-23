# Trusses and springs: two-node line elements

FEBio's `linear-truss` domain and its `discrete` domain with spring materials: two-node members
with an axial force, chordae first among them. The note leans on
[dynamics.md](dynamics.md) for mass and mass damping and on [sensitivity.md](sensitivity.md) for the
adjoint. The form and its rules are in [README.md](README.md#the-form-of-a-note). The decision ids
C1 to C14 and the item ids G1 to G6 are permanent.

## 1. Summary

- **Two FEBio domains, one mechanics.** `TrussDomain` (one per part) and `DiscreteDomain` (one
  per spring law) share the kernels of `elements/line2.py`. Both run in static and dynamic steps
  and agree with FEBio on small inputs, suite problems and `Parametric_Mitral.feb` of project 153.
- **FEBio's laws:** `linear truss`; `linear spring`, `tension-only linear spring` and
  `nonlinear spring` (a point curve with linear interpolation, or a `math` expression, in the
  three measures). A load curve on `E` or `scale` cuts and restores a chord, as in FEBio.
- **Additions, each in [beyond_febio.md](beyond_febio.md):** rest length as a parameter array (A1);
  `tension-only linear truss` (A2) and its smooth form (A3); `smooth tension-only linear spring`
  (A4); the axial force of a truss as an output (A5); the chord force on a node set (A6); the
  `Ogden truss` laws (A11); where a truss is anchored as a parameter (A12); `superelastic truss`
  (A18, [nitinol.md](nitinol.md)). FEBio's behavior stays the default: `trusses="febio"`,
  `springs="febio"`.
- **Gradients** of every parameter through a solve and a dynamic run; chord tension and chord
  force are kernel outputs (sections 8 and 13).
- **Refused** by the coverage report: point curves other than linear (suite `di04`), the other
  discrete materials, `wire` entries, empty discrete sets, a curve on a parameter
  `CURVE_PARAMETERS` does not list, a truss part without a positive area.

## 2. From the input to a term

```mermaid
flowchart TB
    tin["Truss part: line2 elements,<br/>linear-truss domain, cross_sectional_area,<br/>truss material"] --> tlaw["Uniaxial law of ln(lambda)<br/>Kirchhoff stress and slope"] --> td["TrussDomain<br/>rest length, area, anchors,<br/>material row, consistent mass"]
    sin["Discrete section: DiscreteSet,<br/>discrete_material, discrete"] --> slaw["Spring law of the measure<br/>force and slope"] --> dd["DiscreteDomain<br/>one per law, one row per set,<br/>rest length per spring"]
    td --> k["line2.py: N e on the nodes;<br/>(dN/dl - N/l) e (x) e + (N/l) I"]
    dd --> k
    k --> sys["System: residual and four fixed blocks per element"]
    td --> out["stress, truss stretch; axial force (ours)"]
    dd --> out2["discrete element variables"]
    sys -.-> g["adjoint: every parameter array"]
```

## 3. The published chord models

Two forms of chordae appear in published FEBio valve models:

- **Trusses.** Mangine, Laurence et al., "Effect of Parametric Variation of Chordae Tendineae
  Structure on Simulated Atrioventricular Valve Closure" (Ann Biomed Eng, doi
  10.1007/s10439-026-04310-7; arXiv 2411.09599): branched networks of `linear truss` elements
  on quad4 Lee-Sacks shells, in a dynamic step with mass damping and the contact potential. The
  paper names an Ogden law as the better chord material. Its four inputs are project 153 of the FEBio model repository, and
  `Parametric_Mitral.feb` is compared with FEBio (section 10).
- **Springs.** The open mitral input of the model repository (file 3572) has 100 `nonlinear
  spring`s in 8 sets: measure elongation, a three-point curve that is zero up to a slack
  elongation (2, 3, 4 or 12) and rises with unit slope, `scale` 30 or 60. That is
  `tension-only linear spring` with E = `scale` and `slack_length` = the knot
  (`chord_curve_closed_form`, `materials/discrete.py`).

## 4. What FEBio does

Our reading of FEBio at `e4df3f8` (4.13.0): `FEBioMech/FELinearTrussDomain.cpp`,
`FETrussMaterial.cpp`, `FEElasticTrussDomain.cpp`, `FEDiscreteElasticDomain.cpp`,
`FESpringMaterial.cpp`, `FENonlinearSpring.cpp`, `FESolidDomainFactory.cpp`, `FEBioMechPlot.cpp`,
`FEBioMechModule.cpp`, `FEBioXML/FEBioDiscreteSection.cpp`, `FECore/PointCurve.cpp`.

**Trusses.** `Elements type="line2"` (or `truss2`); a truss material on two-node elements selects
`linear-truss`, written in inputs as `BeamDomain ... type="linear-truss"` with
`cross_sectional_area`, which `Init` requires positive. `linear truss` has `E`, `v` (default 0.5)
and `density`. With lambda = l/L, V = L A:

| Quantity | FEBio |
| --- | --- |
| Kirchhoff stress | tau = E ln(lambda); no cut-off in compression |
| Axial force | N = tau V / l along the current axis |
| Stiffness | (V / l^2)(E - 2 tau) e (x) e + (tau V / l^2) I, times alpha_f |
| Mass | Consistent: rho A L0 / 3 on the diagonal, rho A L0 / 6 off it (`ElementMassMatrix`) |
| Dynamics | Inertia and body forces (so `mass damping`); with alpha_f below 1 the ends at interpolated positions; `BodyForceStiffness` without alpha_f |
| Output | `stress` (Cauchy, tau / J, J = lambda^(1 - 2v)) and `truss stretch`; no axial force, no log name for either |

FEBio has no zero-length guard for a truss. `elastic-truss` evaluates a solid material at F =
diag(lambda, lambda^-v, lambda^-v); by our reading its stiffness uses k = E with the linear-truss
expression commented out (also at develop `552138d`), its geometric term reads a stress `Update`
never sets, and it takes the length as L0 / lambda: question 7 of [materials.md](materials.md).

**Springs.** `FEDiscreteElasticDomain`, registered as `discrete`, on `displacement`, with no mass.
A `DiscreteSet` holds node pairs; `discrete` pairs a set with a `discrete_material` by its position
in the file; `type="wire"` is a deformable spring domain.

| Material | Force |
| --- | --- |
| `linear spring` | F = E dl, dl = L - L0; `E > 0` |
| `tension-only linear spring` | F = E (dl - `slack_length`) at or beyond the slack length (extension >= 0 is active), zero below |
| `nonlinear spring` | F = `scale` f(s), s the `measure`: elongation, strain or stretch; f a point function or `math` (`FEMathFunction`, derivative symbolic) |

The stiffness is (E - F/L) e (x) e + (F/L) I with E = dF/dL. A spring of zero current length uses
F = 0, L = 1, e = (1, 1, 1) in the force and stiffness, and its plot and log variables are computed
from the nodes without the guard. `PointCurve::derive` takes the slope by a central difference.
Plot variables `discrete element force`, `signed force`, `stretch`, `elongation`, `percent
elongation`, `direction`, `length`, `strain energy`; log variables `discrete element force`
(signed), `elongation`, `stretch`. FEBio's other discrete materials (`experimental spring`,
`discrete composite`, `Hill`, `torsion spring`) are not read here.

**The two are one case.** With dN/dl = V / l^2 (E - tau) for the truss and E for the spring, both
stiffness blocks are (dN/dl - N/l) e (x) e + (N/l) I: each FEBio tangent is the exact derivative
of its force (with alpha_f = 1).

**Load curves on parameters** (FEBio develop at `a2a2bdac`: `FECore/FEModel.cpp`, `FESolver.cpp`,
`FEAnalysis.cpp`, `FEParamValidator.cpp`). A float parameter with `lc` is the input's value times
the curve's. `FESolver::InitStep(newTime)` evaluates the curves once per time step, before its
first iteration, and validates every material again. A truss's `E` is an `FEParamDouble` with a
scale factor, validated on the input's value, so a curve may take it to zero (a cut chord). A
spring's `E` and `scale` are plain doubles set to the scaled value; `E > 0` of the linear springs
then fails at that time step ("Invalid value for parameter", no retry). `newTime` is taken before
it is clamped to the step's end, so in a time step that would overshoot, the curves are read past
the end.

**Differences from FEBio**, each a row of [deviations.md](deviations.md):

- Row 4: the slope of a point curve is the exact slope of the active segment; FEBio's central
  difference agrees to about 1e-7 away from a knot and gives the mean of the two slopes at one.
- Row 8: a truss of zero length (or rest length) writes a status code and the attempt fails.
- Row 8o: curves are read at the clamped time.
- Row 18: one spring term per law, not one domain per `discrete` entry (C7).
- Row 24: only `type="spring"` discrete entries.
- The list of what agrees by construction holds the force and stiffness, the slack rule and the
  zero-length guard.

## 5. Design

| Topic | As built |
| --- | --- |
| Shared kernels | `axial_internal_force`, `axial_stiffness` (four 3x3 blocks at fixed positions), `sum_axial_force`, `sum_force_on_entries`; `update` stores N and dN/dl per element |
| Law | A uniaxial model (`materials/uniaxial.py`) compiled into the update kernel: ln(lambda) and Kirchhoff stress for trusses, FEBio's measure and force for springs (C2) |
| Truss arrays | `rest_length`, `area`, `params` (one row per part, or per element via `region`) and `reference_position` (the ends at zero displacement), all with gradients. Rest length defaults to `geometric_length`, computed by a kernel with the update's arithmetic, so an undeformed element has a stretch of exactly 1 on every device and a tension-only law is active there (C3) |
| Spring batches | One `DiscreteDomain` per law, holding every set with it; one parameter row per set, a rest length per spring. Parameters are named `<set>.material` and `<set>.rest_length`, views of the domain's arrays; a truss part's are `<part>.material`, `.area`, `.rest_length`, `.reference_position`. A part and a set of one name are refused (`System.parameters`) |
| Tension-only and smooth laws | `tension-only linear truss`: tau = E ln(lambda) for lambda >= 1, zero below, active at 1 as FEBio's spring is at its slack length. Smooth forms round the corner over w: zero below -w, E (x + w)^2 / (4 w) inside, E x above (x the log strain for trusses, the extension for springs); within E w / 4 of the tension-only law, exact tangent, no data-dependent branch (`materials/models/linear_truss.py`, `linear_spring.py`) |
| `trusses` choice | `build_system(trusses=...)`: `"febio"` (default), `"tension-only"`, `"smooth"` with `truss_smoothing_strain` required; reaches every `linear truss` and `Ogden truss` part, leaves a tension-only material as it is, and the coverage report lists each part (`TRUSS_MODES`, `elements/line_builders.py`) |
| `springs` choice | `springs="smooth"` with `spring_smoothing_length` required runs every `tension-only linear spring`, and every `nonlinear spring` whose curve is that law, as the smooth law; others unchanged (`SPRING_MODES`) |
| Ogden truss | tau = sum_j c_j / m_j (lambda^m_j - lambda^(-m_j/2)), FEBio's six Ogden terms and defaults, incompressible, so the Cauchy stress is tau; tension-only forms are the law at a ramp of ln(lambda) (`materials/models/ogden_truss.py`). The sum of c_j must be positive, no m_j zero |
| Load curves | `lc` on `E` of every linear truss and spring law and on `scale` of `nonlinear spring` (`CURVE_PARAMETERS`, `materials/discrete.py`). The rows keep the input's values and `factor` (`line2.ParameterCurves`) the curve values, written once per time step at the step's time; kernels use the product. A linear spring's scaled `E` at or below zero raises `InvalidParameterError`, as FEBio stops |
| `math` force | The expression becomes a Warp function returning value and exact derivative (`nonlinear_spring_math`); a second free name is refused |
| Mass | Trusses: FEBio's consistent mass with the node distance L0, written from the area array at every update (`write_mass`, `add_lumped_mass`), so the mass and a body force follow the area and carry its gradient. A changed rest length does not change the mass. Springs: none |
| Zero length | Truss: status `NEGATIVE_JACOBIAN`, the attempt fails (row 8). Spring: FEBio's guard in force and stiffness, not in outputs ([output.md](output.md)) |
| Outputs | FEBio's truss and spring variables; the axial force N in `StateResult.axial_force` and, with `--axial-force`, outside FEBio's files (G1, C12). `force_on(state, weight)`: the resultant chord force on a node set, as a vector kernel |
| Slack junctions | A free node held only by slack tension-only trusses has no stiffness; nothing regularizes it, and a failed step names the nodes (`slack_junctions`) |
| Junction nodes | A node only trusses or springs use has one `displacement` entry; at a shell node they act on its front face. FEBio's shell-solid tie (`FindSSI`) looks at solid domains only, so the coverage refusal applies to solids only (`compiled.py`) |
| Loads | `nodal_load`, `nodal_force` (`FENodalDOFLoad`, `FENodalForce`), one differentiable value per node |

One domain for trusses and springs was rejected: FEBio keeps them apart, and a truss has mass and
area where a spring has neither. `warp.fem` has no line geometry, so both are dedicated kernels;
Newton holds springs as flat per-spring arrays of the same shape, with a law that carries
compression; Warp's forward-mode jets, after 1.19.0, are not in the pinned release and not tried.

## 6. What the cases show

- **The suite's stored value is a usable reference.** With `-task=test` FEBio logs
  `solution_norm` (`FELogSolutionNorm`, the L2 norm of the solution at the free degrees of
  freedom) for an input without data records, and the suite stores the last value with the step
  and iteration counts in `code/linuxGoldStandards.py` (suite commit `986005f`). `bt01`, `di01`
  and `di02` reproduce it (`SuiteTests`); this bears on [output.md](output.md) O1.
- **The first tangent of `bt01` is singular**: at zero stress the trusses have mechanisms. The
  dense check solver refuses it; conjugate gradients solve it ([linear_solve.md](linear_solve.md) L4).
- **FEBio's `linear truss` carries compression in a run**: `ch_truss_chords` with its load
  reversed converges in both codes with every chord compressed (C1). A compressed chord adds
  negative stiffness across its axis, a slack tension-only chord adds none; mass and damping in
  a dynamic step offset both.
- **A tension-only network can lose its support in one Newton iteration** of a static step, so
  the tests with a slack chord use a clamped shell patch or a dynamic step.
- **A branched `linear truss` network whose force passes through zero does not converge in
  FEBio**: the junction buckles, so `vl_fold_truss_chords` keeps its network taut.

## 7. Decision points

| Id | Question | Decision | Decides |
| --- | --- | --- | --- |
| C1 | Compression in chords: FEBio's `linear truss` has no tension-only form | Both: `linear truss` as FEBio has it, and `tension-only linear truss` (A2). Open: whether it belongs in FEBio, with this name and rule at lambda = 1 | Jeff, Steve |
| C2 | A nonlinear chord material | (b), a uniaxial law on the `linear-truss` structure: the `Ogden truss` (C13). (a), `elastic-truss`, waits on question 7 of [materials.md](materials.md); with Ogden on one truss it did not converge in FEBio | Jeff, Steve |
| C3 | Rest length as a parameter | (b): an array per element, defaulting to the node distance; outputs are measured from it, the mass keeps the node distance | Team; Warp team for the gradient path |
| C4 | Which chord target first | Both exist | MJ |
| C5 | An open valve input with truss chordae | Project 153 of the FEBio model repository: four inputs with `linear truss` chords; `Parametric_Mitral.feb` is compared with FEBio (`tests/test_model_repository.py`, `test_parametric_mitral_against_febio`) | MJ |
| C6 | Granularity of parameters | One material row per part or set, as the input gives it; area and rest length per element. One row per element is accepted | MJ, Warp team |
| C7 | How springs are grouped | One term per spring law, sets keeping FEBio's names: one launch for a valve's chordae ([deviations.md](deviations.md), row 18) | Steve, Warp team |
| C8 | Chord tension of a truss as an output | An output here named `axial force`, as a kernel for objectives, and written outside FEBio's files (G1). A FEBio plot variable if the FEBio team sees use for it | Steve, MJ |
| C9 | Gradients at the slack corner | FEBio's laws for results compared with FEBio; the smooth laws (A3, A4) and `trusses="smooth"`, `springs="smooth"` as options for optimization, off by default | MJ, Jeff, Warp team |
| C10 | Shape matching with FINESSE in view | (a) FINESSE's `sliding-elastic` with tension against a rigid target, built in its penalty form ([shape_enforcement.md](shape_enforcement.md)); (b) a misfit to a target surface as an objective, not built. Open | MJ, Jeff, Steve; Warp team for (b) |
| C11 | Scope and order of G1 to G6 | All six, built | MJ |
| C12 | The chord tension in FEBio's plot file ([output.md](output.md), section 3.5) | (a) never under a name of our own, and (c) ask the FEBio developers for a variable | MJ |
| C13 | The nonlinear law of G5 | Ogden, with FEBio's six terms, since FEBio has it to compare with. A stress-stretch curve or another published chord law stay open | MJ |
| C14 | How a rest length is given outside code | (a) in code only (`rest_length` of `build_system`, or the parameter arrays). A file beside the input, or a tag FEBio would refuse, are open | MJ |

## 8. Gradients

FEBio has no adjoint, so every reference is a central difference of this code.

| Point | Statement |
| --- | --- |
| Tangent, parameters | The stiffness blocks are the derivative of the force, so Newton and the adjoint share them; every array of section 5 is in `parameters()` |
| Chord tension and force | `axial_force(state)` or `force_on(state, weight)` on a tape after `solve_on_tape`; through a run, `chord_tension_gradient` (`sensitivity/chord_tension.py`) adds the direct dependence on the truss parameters to the part through the displacements, and what the tension reads of the State before: the history of a superelastic truss, and u_{n-1} at alpha_f below 1, where the tension is that of the results, at alpha_f u_n + (1 - alpha_f) u_{n-1} |
| Smoothness | E ln(lambda) is smooth; the tension-only laws have a corner where the adjoint gives the taut side; the forward sweep's difference may cross it, and then warns for a rest length or anchor, not for a spring's `slack_length`; the smooth laws have none (C9) |
| Anchors | `reference_position` for a node only trusses use; `anchor_gradient` with the rest lengths kept or following (A12) |
| Mass | Follows the area, in the run, the adjoint and the initial accelerations |
| Load curves | With respect to the input's value, the curve value a factor; zero while a chord is cut (`test_chord_switches.py`) |
| None | Network topology; truss density; a spring's end position; a `math` expression's constants |

## 9. FINESSE

FEBio FINESSE (Laurence, Sabin, Sulentic, Daemer, Maas, Weiss, Jolley, Ann Biomed Eng, doi
10.1007/s10439-024-03637-3; arXiv 2407.09629) makes a simulation match an imaged valve shape with
a `sliding-elastic` interface with tension ([shape_enforcement.md](shape_enforcement.md)) and
emulates the chordae by a force on the free edge. With chords in the model and the adjoint they
can be unknowns: `examples/chordae/recover_chord_lengths.py` recovers four chord rest lengths of a
quad4 patch from a target shape made by the model itself (`ChordLengthRecoveryTests`). Whether
chord lengths are identifiable from an imaged shape is open (C10).

## 10. Tests

| File | What it holds | Reference |
| --- | --- | --- |
| `test_material_springs.py` | Point function, nonlinear spring and linear truss laws against FEBio's formulas, the mitral chord sets | FEBio source |
| `test_truss_and_spring_elements.py` | Terms against FEBio's formulas; `ch_truss_chords`, `ch_spring_chords`, shell patches on chords; `bt01`, `di01`, `di02`; chord tension gradients | FEBio 4.13.0; suite `986005f` |
| `test_truss_chordae.py` | Rest lengths (G2, `ch_truss_rest_length`); `vl_fold_truss_chords` (G3); the smooth truss law and the `trusses` choice (G4) | FEBio 4.13.0 |
| `test_ogden_truss.py` | `Ogden truss` against one hex8 of FEBio's `Ogden` in uniaxial stress (`ch_ogden_uniaxial`, `ch_ogden3_uniaxial`), closed forms, gradients (G5) | FEBio 4.13.0 |
| `test_truss_force_output.py` | N = s A lambda^(-2v) against FEBio's plot file; the written files (G1) | FEBio 4.13.0 |
| `test_truss_design_gradients.py`, `test_truss_gradient_table.py` | Anchors, mass that follows area, closure gradients, the table of section 13 and the refusals (G6) | Central differences |
| `test_spring_outputs_and_gradients.py` | `ch_spring_zero_lengths` (FEBio's 0, inf and NaN), spring gradients through dynamic steps, the three measures, empty sets | FEBio 4.13.0 |
| `test_chord_switches.py` | `cs_truss_cut`, `cs_truss_cut_step`, `cs_spring_cut`, `cs_linear_springs`, `cs_spring_math`; the range check | FEBio develop `a2a2bdac` |
| `test_truss_damping_tangent.py` | Mass damping on trusses at alpha_f below 1 ([dynamics.md](dynamics.md) D4) | FEBio develop |
| `test_febio_suite.py`, `test_dynamics.py` | `di03`, `dy16`, `dy17` | Suite values |
| `test_model_repository.py` | `Parametric_Mitral.feb` of project 153: displacement and the axial force of every chord at the last state | FEBio 4.13.0 |

The suite inputs are not copied into this repository ([verification.md](verification.md)).

## 11. Not built

The other discrete materials and point-curve interpolations (`smooth`, used by `di04`); deformable
springs (`wire`); springs and trusses with FEBio's rigid rotation degrees of freedom
([rigid_bodies.md](rigid_bodies.md)); laws with history on springs; chord rupture and other
failure criteria; viscoelastic chords; a log name for the truss stretch or the axial force (FEBio
has none).

## 12. Depends on

The `Term` contract of the run path, the uniaxial family of the material layer, and
[dynamics.md](dynamics.md) for mass, mass damping and alpha_f below 1.

## 13. Trusses for chordae

Chords that behave as chords do in a closure run, and a chord's length, area, material and anchor
as design variables with gradients. The items, which code and tests cite:

| Id | What | Built as | Test |
| --- | --- | --- | --- |
| G1 | Chord tension in the written results | `output/truss_force.py`: `write_axial_force`, `--axial-force`, `axial_force_from_febio` (A5) | `test_truss_force_output.py` |
| G2 | What outputs mean with a changed rest length | `build_system(rest_length=...)`; a coverage row for every part or set whose rest lengths are not the node distances (A1) | `test_truss_chordae.py` |
| G3 | A valve-like case with truss chords | `vl_fold_truss_chords` (`references/small_problems/generate_trusses.py`): a folded quad4 strip, a branched network with a junction, pressure, mass damping, self-contact, one compressed chord, a dynamic step | `test_truss_chordae.py` |
| G4 | Tension-only chords without editing the input, and a smooth form | `trusses="tension-only"`, `"smooth"`; `smooth tension-only linear truss` (A2, A3) | `test_truss_chordae.py` |
| G5 | A nonlinear chord law | `Ogden truss` and its two tension-only forms (A11, C13) | `test_ogden_truss.py` |
| G6 | Gradients for chord design | `chord_tension_gradient`; `reference_position`, `move_anchor`, `anchor_gradient` (A12); mass that follows area | `test_truss_design_gradients.py` |


### Extent of the gradients

Each cell is the adjoint against central differences of the run on `ch_truss_rest_length`
(three trusses to a free junction) for a junction displacement and a weighted sum of axial forces
(`test_truss_gradient_table.py`, which holds the tolerance; a few scalars per parameter in the
quick tier, every scalar in the all tier).

| Law | Parameters | Static solve | Dynamic steps |
| --- | --- | --- | --- |
| `linear truss` | E, v, area, rest length, both ends, loads | One truss compressed | Tested |
| `tension-only linear truss` | The same | From a pretension, all taut; one-sided at zero strain | One truss slack at the end |
| `smooth tension-only linear truss` | The same and the smoothing strain | Two inside the band, one slack | Tested |
| `Ogden truss` | c1 to c6, m1 to m6, area, rest length, both ends, loads | One truss compressed | Tested |
| `tension-only Ogden truss` | The same | From a pretension; one-sided at zero strain | One truss slack at the end |
| `smooth tension-only Ogden truss` | The same and the smoothing strain | Two inside the band, one slack | Tested |

- At zero strain a tension-only law is one-sided: the adjoint gives the taut side, and a central
  difference across the corner is refused with the slack junction named
  (`test_a_difference_across_the_corner_is_refused`).
- A slack truss has a gradient of exactly zero in a static step, not in a dynamic run: it carried
  load earlier and its mass follows its area. `v` of the linear laws does not enter the force.
- Refused, with tested messages (`GradientFunctionRefusalTests`): `chord_tension_gradient` off a
  truss part, `run_gradient` on a static run or a missing state, `solve_on_tape` inside a tape, an unknown name in `check_parameter_gradients`.

Springs (`test_spring_outputs_and_gradients.py` on `ch_spring_chords`, and
`test_truss_and_spring_elements.py`): every parameter of the three FEBio laws and the smooth law,
through a static solve and through dynamic steps; `tension-only linear spring` one-sided at the
slack length; the strain and stretch measures through a solve only.
