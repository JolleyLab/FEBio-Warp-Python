# Trusses and springs: two-node line elements

**On the name.** This note was first called "Chordae", after the application it was written for. The elements are general: FEBio's `linear-truss` domain and its `discrete` domain with spring materials, for any two-node member that carries an axial force. Chordae tendineae of the atrioventricular valves are the first application and the source of the examples, and sutures, neochordae and device struts in tension are others. The code has had the general names from the start (`TrussDomain`, `DiscreteDomain`, `elements/line2.py`). The decision points keep their IDs (C1 to C10).

Draft for discussion, November 27, 2026 (v0.3). For Steve Maas, Jeff Weiss, Ryan Black and the Warp team. Nothing here is settled. Section 13, added November 29, is a proposal for the next truss work for chordae. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**What changed from v0.2.** That version was design only. This one comes with a first implementation of both elements for static steps, compared with FEBio, with gradients of chord tension through the solve, and with a first look at what FEBio FINESSE asks of these elements (section 9). The decision points keep their IDs (C1 to C5) and five are added (C6 to C10). C1 was decided on November 27: both a regular and a tension-only truss are offered. Dynamics (mass, inertia, mass damping on trusses) was design only in that version; the truss mass and dynamic steps are built since (section 6, and the verification table).

**Scope.** The two ways chordae are modeled in FEBio valve simulations, as two-node elements:

- **Trusses.** Current practice in the lab's valve models (Mangine, Laurence et al., "Effect of Parametric Variation of Chordae Tendineae Structure on Simulated Atrioventricular Valve Closure", arXiv 2411.09599): branched chord networks of `linear truss` elements.
- **Springs.** The open mitral input in the FEBio model repository (file 3572) uses `nonlinear spring` sets in the `Discrete` section. This closes open item 5 of the [integration note](integration.md).

**The rule followed.** FEBio decides the inputs, the formulations and the outputs. The internals are arranged for Warp: flat arrays over elements, one kernel per call, a fixed block pattern, and every parameter a device array that carries a gradient. Gradients through the solve have no FEBio counterpart, so those choices are FEBio-Warp's own and are marked as such.

## 1. Summary

- **Both elements run in static and dynamic steps and agree with FEBio.** Four small inputs agree with FEBio's log data to 4e-12 or better, and three FEBio test suite problems (`bt01`, `di01`, `di02`) reproduce the suite's stored step counts, iteration counts and solution norms (section 6).
- **One mechanics, two domains.** A truss and a spring are both a two-node element with an axial force N(l). FEBio's two stiffness expressions are the same block, (dN/dl - N/l) e (x) e + (N/l) I, and it is the exact derivative of the force. The two FEBio domains are kept apart as terms and share the force and stiffness kernels.
- **Chord tension is a first-class quantity.** Each domain stores the axial force N per element and can evaluate it as a kernel output, so a tension can be an objective. FEBio writes the spring force but has no output for the axial force of a truss (decision C8).
- **Gradients of chord tension through the solve work and are checked.** With respect to modulus, area and rest length per truss, to stiffness, slack length, curve points and rest length per spring, and to every other parameter of the system (leaflet material, load), against central differences, on blocks and on a quad4 shell patch held by truss chords.
- **Rest length is a parameter array** that defaults to the geometric length, for trusses and for springs. Chord and neochord length become design variables without moving nodes (decision C3).
- **Two truss laws.** FEBio's `linear truss` carries compression: in a FEBio run with the load reversed on a small chord network, each chord carries 2.3 to 2.8 N in compression. Decided November 27 (C1): both are offered, FEBio's `linear truss` as it is, and a `tension-only linear truss` that is the same law with nothing in compression. The second is not a FEBio material, and the coverage report says so.
- **FEBio's `tension-only linear spring` is the closed form of the chord curve** in the valve inputs. The two give the same force and stiffness, and the closed form has the slack length and the stiffness as its parameters, which is the more direct set for gradients.
- **With FINESSE in view, the chords can be the unknowns.** FINESSE has the loaded shape from an image and no chordae, so it emulates them with a force on the free edge. With chords in the model and gradients through the solve, a small example recovers four chord rest lengths, and so the chord tensions, from a target shape in 11 evaluations (section 9). What FINESSE itself needs that is not here is in the same section.
- **Two things found on the way that reach beyond chordae**: the single value stored per problem in the FEBio test suite is the L2 norm of the solution vector, which makes it a usable reference; and the first tangent of the suite's truss problem is singular (section 6).

## 2. From the input to a term

```mermaid
flowchart TB
    tin["<b>FEBio input: trusses</b><br/>Mesh: Elements type line2<br/>MeshDomains: BeamDomain, type linear-truss,<br/>cross_sectional_area<br/>Material: linear truss or tension-only linear truss"]
    sin["<b>FEBio input: springs</b><br/>Mesh: DiscreteSet (node pairs)<br/>Discrete: discrete_material, linear,<br/>tension-only linear or nonlinear spring;<br/>discrete (set, material)"]

    tlaw["<b>Uniaxial law</b>, materials/<br/>linear truss: tau = E ln(lambda);<br/>tension-only: the same, zero below lambda = 1"]
    slaw["<b>Uniaxial law</b>, materials/<br/>spring laws:<br/>F(elongation, strain or stretch)"]

    td["<b>TrussDomain</b>, elements/<br/>one per part: rest length, area,<br/>material rows; consistent mass"]
    dd["<b>DiscreteDomain</b>, elements/<br/>one per spring law: rest length,<br/>set index, material row per set"]

    tin --> tlaw --> td
    sin --> slaw --> dd
    td --> shared["Shared kernels, line2.py<br/>internal force: +N e, -N e<br/>stiffness: 4 blocks per element"]
    dd --> shared
    td --> out1["stress, truss stretch,<br/>axial force<br/>(not a FEBio variable)"]
    dd --> out2["discrete element force,<br/>signed force, stretch,<br/>elongation"]
    shared --> sys["System<br/>residual, block matrix with a fixed pattern"]
    sys -.-> grad["Gradients through the solve<br/>E, A, rest length; spring parameters"]
```

One iteration of one element, the same for both domains:

```mermaid
flowchart TB
    u(["u at the two nodes"]) --> kin["l, e<br/>current length and axis"]
    p(["rest length, area,<br/>material row"]) --> law["law<br/>stress or force,<br/>and its slope"]
    kin --> law
    law --> N["N and dN/dl<br/>stored per element"]
    N --> res["residual<br/>+N e on node a,<br/>-N e on node b"]
    N --> K["stiffness block<br/>(dN/dl - N/l) e (x) e<br/>+ (N/l) I"]
    N --> J["outputs and objectives<br/>chord tension"]
    res -. "tape, reverse" .-> p
    J -. "tape, reverse" .-> p
```

## 3. What the paper does

Read from the full text (arXiv 2411.09599; published version DOI 10.1007/s10439-026-04310-7).

| Item | In the paper |
| --- | --- |
| Chordae | Linear truss elements in FEBio, described as newly implemented. Modulus 150 MPa. Cross-sectional area 1.0 mm^2 (mitral) and 0.44 mm^2 (tricuspid) |
| Geometry | Branched primary and secondary chords generated by the `ValveFEMExport` module of SlicerHeart, from papillary muscle tips to insertion regions. The baseline mitral valve has 114 insertion points |
| Leaflets | quad4 shells, thickness 0.396 mm, isotropic Lee-Sacks |
| Boundary conditions | Annulus and papillary tips fixed |
| Load | Pressure rising linearly over 0.005 s |
| Contact | Potential-based |
| Analysis | Dynamic, generalized-alpha, mass damping on leaflets and chords, automatic time stepping with a largest step of 1e-4 s |
| Findings that bear on design | Moving from non-branched springs to trusses changed the predicted closure. Cross-sectional area had the most influence of the five chord parameters varied |
| Stated limitation | A linear chord material was used; an Ogden model would represent chord tissue better |

So the truss path needs, beyond the element itself: mass and mass damping on trusses, and interior junction nodes that belong only to trusses.

## 4. What FEBio does

From `FEBioMech/FELinearTrussDomain.cpp`, `FETrussMaterial.cpp`, `FEElasticTrussDomain.cpp`, `FEDiscreteElasticDomain.cpp`, `FESpringMaterial.cpp`, `FENonlinearSpring.cpp`, `FESolidDomainFactory.cpp`, `FEBioMechPlot.cpp`, `FEBioMechModule.cpp` and `FEBioXML/FEBioDiscreteSection.cpp` at `e4df3f8`.

**Trusses**

| Item | FEBio |
| --- | --- |
| Input | `Elements type="line2"` (or `truss2`). In the suite inputs the domain is written `BeamDomain ... type="linear-truss"` with `cross_sectional_area` |
| Default domain | A truss material on a two-node line element selects `linear-truss` |
| Material | `linear truss`: `E`, `v` (default 0.5), `density`. Kirchhoff stress tau = E ln(lambda), lambda = l/L. No cut-off in compression |
| Internal force | N = tau V / l along the current axis, with V = L A the reference volume |
| Stiffness | (V / l^2)(E - 2 tau) e (x) e + (tau V / l^2) I, times alpha_f |
| Mass | Consistent: rho A L / 3 on the diagonal, rho A L / 6 off it |
| Dynamics, body forces | Inertial force and body forces (so `mass damping`) are supported on trusses. With alpha_f below 1 the length is taken at interpolated node positions |
| Variable | `displacement` only |
| Reported stress | Cauchy, tau / J along the axis, with J = lambda^(1 - 2 v) |
| Output | `stress`, `truss stretch`. No variable for the axial force |
| `elastic-truss` | A second domain that evaluates any solid material at F = diag(lambda, lambda^-v, lambda^-v). Its stiffness uses k = E with the linear-truss expression commented out. Question 7 of the materials note asks the FEBio team about it |

**Springs**

| Item | FEBio |
| --- | --- |
| Domain | `FEDiscreteElasticDomain`, registered as `discrete`. Two-node elements on the `displacement` variable. It adds no mass |
| Input | A `DiscreteSet` of node pairs in the mesh; in `Discrete`, `discrete_material` entries and `discrete` entries that pair a set with a material by the material's position in the file |
| `linear spring` | F = E dl, with dl = L - L0 |
| `tension-only linear spring` | F = E (dl - `slack_length`) at or beyond the slack length, zero below it |
| `nonlinear spring` | F = `scale` times a function of the `measure` (elongation, strain or stretch) |
| Stiffness | (E - F/L) e (x) e + (F/L) I, with E the slope of the force with respect to length. A spring of zero current length uses F = 0, L = 1, e = (1, 1, 1) |
| Output | Plot: `discrete element force` (the vector), `signed force`, `stretch`, `elongation`, `percent elongation`, `direction`, `length`, `strain energy`. Log: `discrete element force` (signed scalar), `elongation`, `stretch` |
| Other discrete materials | `experimental spring`, `discrete composite`, `Hill`, `torsion spring` |
| `force` of type `math` | `FEMathFunction`: an expression in one variable (the one name that is not a model parameter), with its derivative taken symbolically for the stiffness |

**Load curves on the parameters** (FEBio develop at `a2a2bdac`: `FECore/FEModel.cpp`, `FESolver.cpp`, `FEAnalysis.cpp`, `FEParamValidator.cpp`). Any float parameter takes an `lc`: its value is the input's times the curve's. `FESolver::InitStep(newTime)` evaluates the curves at the time the step solves for, once per time step and before its first iteration, then validates every material again. A truss's `E` is an `FEParamDouble`, which gets a scale factor; its validator reads the input's value without it, so a curve may take `E` to zero and the run goes on (a cut chord). A spring's `E` and `scale` are plain doubles, set to the scaled value; `E > 0` of the two linear springs then fails at the time step where the curve reaches zero ("Invalid value for parameter", error termination, no retry). `scale` has no range. One quirk, which applies to every curve and is not specific to these: `newTime` is the time before it is clamped to the end of the step, so in the time step that would overshoot the end, the curves are evaluated past it. Not followed here: curves are read at the clamped time ([deviations.md](deviations.md), row 8o).

In the open mitral input: 100 springs in 8 sets. Every set uses `measure` elongation and a three-point curve with linear interpolation and extrapolation. The curve is zero up to a slack elongation (2, 3, 4 or 12 in the file's length unit) and rises with unit slope after it. `scale` is 30 or 60. That is the law of `tension-only linear spring` with E = `scale` and `slack_length` = the knot.

**The two are one case.** With N the axial force and l the current length:

| | N | dN/dl | Stiffness block (dN/dl - N/l) e (x) e + (N/l) I |
| --- | --- | --- | --- |
| Truss | tau V / l | V / l^2 (E_t - tau) | V / l^2 (E_t - 2 tau) e (x) e + (tau V / l^2) I, FEBio's expression |
| Spring | F | E | (E - F/l) e (x) e + (F/l) I, FEBio's expression |

So both FEBio tangents are exact derivatives of their forces (with alpha_f = 1), and both elements can share the force and stiffness kernels.

## 5. Design

| Topic | Design | Follows FEBio | Chosen for Warp |
| --- | --- | --- | --- |
| Domains | `TrussDomain` (one per part) and `DiscreteDomain` are terms: `update`, `residual`, `linearize`, `parameters` | Two separate domains, with FEBio's type names | Shared kernels for force and stiffness (`elements/line2.py`). The solver knows nothing about either |
| Law | The domain calls a uniaxial law from the material layer: stress and slope from the logarithmic stretch (truss), or force and slope from FEBio's deformation measure (spring) | `linear truss`, the three spring materials | The law is a function compiled into the domain's `update` kernel. Another law plugs in without touching the domain, which is how the tension-only truss was added (decision C2) |
| Tension-only truss | Material type `tension-only linear truss`, with the parameters of `linear truss`: tau = E ln(lambda) for lambda at or above 1, zero below. Active at lambda = 1, so an unstressed chord has stiffness in the first iteration | Not in FEBio. The name and the rule at the slack point follow FEBio's `tension-only linear spring` (extension >= 0 is active) | Exact tangent. The coverage report marks the material as FEBio-Warp only, since FEBio will not read an input that uses it |
| Per-element data | Rest length and area are arrays over elements. Material parameters are rows, with an index per element | FEBio holds area per element and takes the rest length from the reference node positions | Arrays are what gradients need. Rest length defaults to FEBio's value (decision C3) |
| Spring batches | One `DiscreteDomain` per spring law in use, holding every discrete set with that law; one parameter row per set | FEBio makes one domain per `discrete` entry | The eight chord groups of the open mitral input are one launch (decision C7) |
| Names | Spring parameters and outputs are keyed by FEBio's discrete set names: `A1.material`, `A1.rest_length`, and results per set. Truss parameters are keyed by the part name: `Chords.material`, `Chords.area`, `Chords.rest_length` | FEBio's own names for sets and parts | Each set's entry is a view of the domain's array, so values and gradients are shared with the one array the kernel reads. A part and a discrete set with the same name are refused |
| Blocks | Four 3x3 blocks per element at fixed positions | | The block pattern never changes, as for every term |
| Axial force | `update` stores N per element. `axial_force(state)` evaluates it into arrays of its own, for outputs and objectives | Springs: `discrete element signed force` | For trusses this is an added output (decision C8) |
| Chord force on a node set | `force_on(state, weight)` sums, over the nodes with weight 1, the force the elements exert on them: the chord force on a papillary tip, as a vector | Not a FEBio variable. It is the sum FEBio's `discrete element force` (the vector per spring) gives over the springs at those nodes, and for a fixed tip loaded by nothing else it is minus the reaction there | One kernel over the elements (`sum_force_on_entries`), so it can be an objective on a tape. On both domains |
| Rest length on the device | The default rest length is computed by a kernel with the arithmetic of the update kernels (`geometric_length`) | FEBio computes the initial and the current length with one code path, so an undeformed element has a stretch of exactly 1 and a tension-only law is active there | With the rest length from NumPy on the host, the kernel's length on CUDA differed from it in the last bit for about one element in nine, and one undeformed tension-only truss or spring in twenty started slack. On CPU the two agreed |
| Smooth tension-only spring | Material type `smooth tension-only linear spring`: `E`, `slack_length`, `smoothing_length` w. Zero below slack - w, E (x + w)^2 / (4 w) within w of the slack length, E x above | Not a FEBio material. Names, parameters, measure and the branch at the slack length are those of `tension-only linear spring`, and it is that law outside the band and for w = 0. FEBio's own smooth curve is a `nonlinear spring` with `smooth` interpolation, which is not implemented here and is not tension-only for a three-point chord curve | Force and stiffness are continuous, the tangent is exact, and the kernel has no data-dependent branch. For optimization (decision C9). The coverage report marks an input that uses it as not a FEBio input. `chord_curve_closed_form` gives E and the slack length of a chord curve |
| Junction nodes | A node used only by trusses or springs has one entry (`displacement`). A node shared with a shell uses the shell node's `displacement` entry, the front face | FEBio's domains use the displacement variable. Its shell-solid tie (`FindSSI`) looks at solid domains only | The coverage rule that refused shells sharing nodes with other parts now applies to solids only |
| Failure | A truss of zero length writes a status code and the step is rejected. A spring of zero length uses FEBio's guard in its force and stiffness, and not in its outputs, which are FEBio's unguarded values ([output.md](output.md)). A discrete set without springs is refused by the coverage report; FEBio 4.13.0 does not read one either | FEBio's truss has no guard for zero length; its springs do | A kernel cannot throw |
| Load curves on chord parameters | An `lc` on `E` of the linear trusses (`linear truss` and the two tension-only forms), on `E` of the linear springs (all three) and on `scale` of `nonlinear spring`. The parameter rows keep the input's values and a second array of rows, `factor`, holds the curve values (`elements/line2.py`, `ParameterCurves`); the kernels use their product. `factor` is written on the host when the domain is evaluated at a time it was not last written for, so once per time step, at the step's time | FEBio's value, set at the time of each time step; FEBio's range checks: a truss's `E` may reach zero, a linear spring's `E` stops the run at that time step (`InvalidParameterError`). `CURVE_PARAMETERS` in `materials/discrete.py` lists what takes a curve; a curve on another parameter of these materials is refused | The input's value stays the design variable, with the curve value as a factor at each step (section 8). No kernel per curve and no change of the parameter array during a run. How a chord is cut, restored, or switched on in a later step |
| `math` spring force | `force type="math"` of `nonlinear spring`: the expression (`model/math_expression.py`, `MathFunction`) becomes a Warp function that returns the value and the exact derivative together, node by node of its syntax tree (`nonlinear_spring_math`). The kernel is fixed by the expression and the measure; `scale` is the one parameter | FEBio's names, functions and constants (`pi`, `e`); its derivative is symbolic, this one is forward mode, the same to rounding. An expression with a second name (a model parameter, for FEBio) is refused | Springs with the same expression share a kernel |
| Reaction forces | Both terms are marked internal | Both are elastic domains | |
| Loads added | `nodal_load` and `nodal_force` as one small term, because the suite's truss and spring problems use them | `FENodalDOFLoad`, `FENodalForce` | The scale is a device array with one value per node, so a force per node carries a gradient (section 9). It is also the port decision S9 of [sensitivity.md](sensitivity.md) describes |
| Mass | `TrussDomain.mass_blocks()` returns FEBio's consistent mass per element, with the geometric length as FEBio (`m_L0`), not the rest length parameter. Springs have none | `ElementMassMatrix`; `FEDiscreteElasticDomain` adds no mass | It enters a dynamic step through the same four block positions ([dynamics.md](dynamics.md)). Computed once when the system is built, so it carries no gradient yet |

**What Warp and Newton have for this, as far as we can tell.**

| Piece | Reading |
| --- | --- |
| `warp.fem` (1.19.0) | Its geometries are grids and triangle, quadrilateral, tetrahedral and hexahedral meshes. We found no line geometry, so both elements are dedicated kernels, as the quad4 shell is |
| Newton | Its model holds springs as flat per-spring arrays (`spring_indices`, `spring_rest_length`, `spring_stiffness`, `spring_damping`). The arrays here have the same shape, so a chord set should map onto them directly. The spring kernel of its semi-implicit solver, the one we read, is linear in l minus the rest length with a damping term, so it carries compression and has no slack |
| Jets | Warp's main branch after 1.19.0 has forward-mode jets (`wp.JetSpace`), which could give a tangent from a force or an energy without writing it by hand. Not in the pinned release and not tried; it bears on decision S10 of [sensitivity.md](sensitivity.md) |

**Alternative considered.** One domain for trusses and springs. Rejected as before: FEBio keeps them apart, a truss has mass and area and a spring has neither, and their inputs come from different sections of the file. Sharing the kernels gets the benefit without merging the domains.

## 6. Initial explorations

In double precision. The numbers below were produced on CPU. The tests also run on a GPU (Quadro RTX 8000, `cuda:0`, Warp 1.19.0): the full tier passes there, 187 tests with the suite problems included, as does the quick tier on CPU. One source change was needed for the GPU, described under "Rest length on the device" below. FEBio is 4.13.0 built from source at `e4df3f8` without MKL (skyline solver), by `tools/build_febio.sh`.

**Against FEBio**

| Case | What it exercises | Compared | Agreement |
| --- | --- | --- | --- |
| `ch_chord_slack_tension` (existing) | One nonlinear spring from slack into tension and back, in a run | Spring force and reaction at 25 times, FEBio log data | Exact to the digits logged |
| `ch_truss_chords` (new) | A hex8 block held by four truss chords from one fixed point, pulled by a nodal load | Displacements, reactions, truss stress, 11 times; iteration counts | 3e-12; 3 per step in both |
| `ch_spring_chords` (new) | The same block on four springs of FEBio's three spring types; three start slack | Displacements, reactions, spring forces; iteration counts | 2e-12; the same counts in both |
| `shell_patch_truss_chords` (new) | Nine quad4 shells, one edge clamped, the opposite edge held by four truss chords. Trusses sharing nodes with shells | Displacements, shell and truss stress; iteration counts | 4e-12; 3 iterations per step in both |
| Suite `bt01` | 59 trusses, static, nodal load | Steps, iterations, solution norm stored in the suite | 10 and 20, as stored; norm to 7e-11 |
| Suite `di01`, `di02` | A linear spring on hex8 blocks | The same three | 10 and 30, as stored; norm to 3e-8 and 4e-9 |
| Suite `di03` | Springs between two cantilever boards, nodal force | Without a line search it stops on a negative Jacobian, with or without the springs. With FEBio's line search, built since, it runs: FEBio's 50 steps, solution norm to 3e-9 (FEBio used BFGS; with FEBio's strategy the count is 215 against the suite's stored 252, inside the spread of FEBio's own builds, 213 to 252, [linear_solve.md](linear_solve.md), section 6) | `tests/test_febio_suite.py` |
| Suite `di04` | Nonlinear springs | Not run | Its curves use `smooth` interpolation, which the point function here does not have. The coverage report says so |
| Suite `dy16`, `dy17` | Trusses, dynamic | Both pass; `dy17` on the solution norm with full Newton and on FEBio's counts with FEBio's value in every area | |

**Element checks**

| Explored | Result | Where |
| --- | --- | --- |
| Truss force, stiffness, stress and stretch against FEBio's expressions, 40 random elements in tension and compression | Agree to 1e-11 | `tests/test_truss_and_spring_elements.py` |
| Spring force and stiffness for the three laws, both branches of the tension-only laws | Agree to 1e-11 | Same |
| Stiffness against central differences of the residual, both domains, all laws | Agree to 1e-7 | Same |
| `tension-only linear spring` against the three-point curve | Same force and stiffness to 1e-12 | Same |
| Tension-only truss, 40 random elements | Equals the linear truss where a member is stretched and is zero elsewhere; stiffness agrees with central differences to 1e-7 | Same |
| Tension-only truss in a run, all chords in tension (`ch_truss_chords`) | Equals FEBio's `linear truss` result for the same input to 1e-8 | Same |
| One chord made 30 percent longer on the quad4 patch | As a linear truss it pushes (-0.0024 against tensions of 0.0007 to 0.0058 in the others) and the largest displacement is 0.44; tension-only it carries exactly zero and the largest displacement is 0.30 | Same |

**Gradients through the solve.** The solve is one step on a `wp.Tape` (`solve_on_tape`), and the objective is computed after it by the domain's own kernel, so the tape adds the direct dependence of the tension on the parameters to the dependence through the solution.

| Objective | Parameters | Result |
| --- | --- | --- |
| A weighted sum of chord tensions, truss chords on a block | Every parameter of the system: E, v, area and rest length of each chord, block material, the load on each of four nodes (16 values) | Adjoint against central differences within 1e-5 relative, the test tolerance |
| The same, spring chords on a block | Stiffness, slack length, curve points and rest length of each spring, block material (16 values) | Within 1e-5 relative |
| The same, with two of the four springs slack at the solution | The same 16 values | Within 1e-5 relative; zero for the slack springs' parameters |
| Tension-only truss chords on the quad4 patch, one chord slack at the solution | Modulus, area and rest length of the four chords (10 values) | Within 1e-5 relative; exactly zero for the slack chord's area and rest length |
| Total tension of the 100 chord springs of the mitral input (8 sets, one launch), at a prescribed stretch with 60 chords in tension and 40 slack | The 56 set parameters (scale and curve points) | Tape against central differences within 1e-6 relative |
| Tension of one chord, truss chords on a quad4 shell patch | Area and rest length of the four chords (8 values) | Within 1e-5 relative |
| A displacement of the block held by truss chords | The same 16 values | Within 2e-5 relative |

On the shell patch, the tension of the first chord with respect to the four chord areas is 0.0031, -0.0051, 0.0029 and 0.0004 (force per area, in the units of the input): positive for its own area and negative for the adjacent chord's. This is the demonstration v0.2 proposed, in a static step and on a small patch.

**Chords in compression.** `ch_truss_chords` with its load reversed: FEBio and FEBio-Warp both converge, and each chord carries 2.3 to 2.8 N in compression against the 10 N applied. The tangent stayed positive definite in this case, because the block's own stiffness holds the lower nodes sideways.

**Tension-only chords in a static step.** A structure held only by its chords can lose its support in one Newton iteration. On `ch_truss_chords` with one chord already slack, lengthening a second chord by 1e-4 left the block on two chords in the first iteration and the step failed. The same case with all chords starting at their rest length runs. This is the situation the valve models avoid by running dynamics with mass damping, and it is the reason the tension-only tests with a slack chord use the clamped shell patch.

**Two findings that reach beyond chordae.**

- **The suite's stored value is a usable reference.** The suite runs FEBio with `-task=test`, which logs `solution_norm` (the L2 norm of the solution vector, `FELogSolutionNorm`) for an input with no data records of its own, and stores the last value with the step and iteration counts in `code/linuxGoldStandards.py`. The three problems above reproduce it from release builds without running FEBio here. [remaining_areas.md](remaining_areas.md) and [output.md](output.md) describe this value only as "one value"; this bears on decision O1.
- **The first tangent of `bt01` is singular.** At zero stress the truss has mechanisms: rank 55 of 66 free unknowns. The dense check solve refuses it, conjugate gradients solve it, and the FEBio build used here (skyline solver) stops with a NaN in the solution, while the suite records a normal run for release builds. This bears on decision L4 of [linear_solve.md](linear_solve.md) and on which FEBio build is pinned.

**Cost of the spring kernels.** `nonlinear spring` with the three-point chord curve, random node pairs, milliseconds, best of 7 after a warm-up, on an Intel i9-9940X and a Quadro RTX 8000 (`tools/time_springs.py`). Single runs of the script, not a benchmark.

| Springs | Kernel | CPU | `cuda:0` | Ratio |
| --- | --- | --- | --- | --- |
| 100 | update | 0.088 | 0.038 | 2 |
| 100 | residual | 0.028 | 0.023 | 1.2 |
| 100 | stiffness blocks | 0.042 | 0.033 | 1.3 |
| 10,000 | update | 0.62 | 0.041 | 15 |
| 10,000 | residual | 0.15 | 0.024 | 6 |
| 10,000 | stiffness blocks | 0.54 | 0.056 | 10 |
| 1,000,000 | update | 95.7 | 0.90 | 107 |
| 1,000,000 | residual | 23.9 | 3.1 | 8 |
| 1,000,000 | stiffness blocks | 25.2 | 2.5 | 10 |

- At the size of a valve (100 springs) the device makes no practical difference: every kernel is under 0.1 ms on both.
- The update kernel, which evaluates the law, gains about 100 times at a million springs; residual and stiffness gain about 10.
- `update` as the run path calls it also reads a status code back to the host. On `cuda:0` that adds about 0.05 ms at small counts (0.084 ms in all at 100 springs) and roughly doubles the update at a million (1.6 ms). This is a run path choice shared by every term, and at valve size it is the larger part of the spring update.
- The chord-length example of section 9 gives the same fitted lengths and tensions on both devices to the seven digits printed, in 11 evaluations on each.
- Not measured: trusses, a full assembly, a solve, single precision.

Not explored: trusses or springs attached to rigid bodies. Explored since: dynamic steps with trusses (suite `dy16`), and the open mitral input in a run, with its chord springs ([contact_in_run.md](contact_in_run.md)).

## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| C1 | Compression in chords. FEBio's `linear truss` has no tension-only form, so a slack chord carries compressive stress, and its geometric stiffness is then negative across the axis. Confirmed in a FEBio run (section 6) | (a) Follow FEBio exactly. (b) Add a tension-only option here. (c) Add it in FEBio first, then follow | **Decided November 27 (MJ): both are options.** `linear truss` as FEBio has it, and `tension-only linear truss` here. Still open for Jeff and Steve: whether a tension-only truss belongs in FEBio too, so that such an input can be compared, and whether the name and the rule at lambda = 1 are what they would choose | Jeff, Steve |
| C2 | Nonlinear chord material (the paper names Ogden) | (a) FEBio's `elastic-truss` with a solid material. (b) A uniaxial law on the `linear-truss` structure. (c) Wait | Depends on the answer to question 7 of the materials note. The domain takes either: its law is a plug point, as the tension-only truss shows | Jeff, Steve |
| C3 | Rest length as a parameter. FEBio takes L from the reference node positions | (a) Geometry only. (b) A per-element rest length array that defaults to the geometric length | (b), now implemented for trusses and springs. Forward results are unchanged; chord and neochord length become design variables without moving nodes. Outputs FEBio computes from node positions (`discrete element stretch`, `elongation`) are computed from the array, which is the same unless it is changed | Team; Warp team for the gradient path |
| C4 | Which target comes first for chordae | (a) Springs. (b) Trusses | Both now exist, for static and dynamic steps. The open mitral input, with springs, was the first to close | MJ |
| C5 | An open valve input with truss chordae | None was identified in the FEBio model repository files read so far | Two small inputs stand in for now (a block and a quad4 shell patch on truss chords), until a model from the paper's workflow can be shared | MJ |
| C6 | How fine the parameters are | (a) One material row per part or discrete set, as the input gives it; area and rest length per element. (b) Everything per element | (a) as the default. A gradient with respect to a row is the gradient for that chord group, which is how FEBio names parameters. The domain also takes one row per element when a per-chord modulus is wanted | MJ, Warp team |
| C7 | How springs are grouped | (a) One term per spring law, all sets with that law. (b) One term per `discrete` entry, as FEBio | (a). One launch for the chordae of a valve. Parameters and outputs are keyed by FEBio's discrete set names (decided November 27) | Steve, Warp team |
| C8 | Chord tension of a truss as an output. FEBio writes `stress` and `truss stretch` for trusses and has no axial force variable | (a) An output here named `axial force`. (b) Derive it from the stress when needed (N = s A L / l for v = 0.5). (c) A plot variable in FEBio, then follow | (a) for now, since objectives need it as a kernel output. (c) if the FEBio team sees use for it. Since November 29 it is written, to files of this package's own and not to the plot file (section 13, G1 and decision C12) | Steve, MJ |
| C9 | Gradients at the slack corner. A tension-only law has a jump in stiffness at the slack length, so the gradient with respect to the slack length is one-sided there | (a) FEBio's law as it is. (b) A smoothed law for optimization, which FEBio does not have | (a) for results that are compared with FEBio. (b) now exists for springs as an option (`smooth tension-only linear spring`, section 5): at the slack length its gradient with respect to the slack length equals the central difference (-E/2), where FEBio's law gives -E from reverse mode and -E/2 from the difference. It differs from FEBio's force by at most E w / 4. Whether optimization on a valve needs it is not yet known. A truss counterpart exists since November 29 (`smooth tension-only linear truss` and `trusses="smooth"`, section 13, G4). Since November 28 the smooth law can also be asked for at build time for an input written with FEBio's laws: `build_system(model, springs="smooth", spring_smoothing_length=w)` runs every tension-only spring, the chord curves of the valve inputs included, with the rounded corner, and the coverage report lists the sets it changes. Off by default. What prompted it: finite-difference checks of gradients through the closure of the open mitral input were off by up to 2.8 percent for chord parameters at a step of 1e-3 and converged to the adjoint as the step shrank ([sensitivity.md](sensitivity.md)) | MJ, Jeff, Warp team |
| C10 | How shape matching is posed, with FINESSE in view (section 9) | (a) FINESSE as it is: a `sliding-elastic` interface with the tension flag pulls the leaflets onto a rigid target surface. (b) The misfit to the target as an objective, minimized over chord and other parameters with adjoint gradients. (c) Both | (c) is where this seems to lead: (a) to reproduce FINESSE and compare with FEBio, (b) for what FEBio cannot do. Neither was built when this was written. Built since as (a), in the penalty form, with gradients through it ([shape_enforcement.md](shape_enforcement.md)); a misfit to a target surface as an objective, (b), is not built. Still open | MJ, Jeff, Steve; Warp team for (b) |

Points of care that are not decisions:

- **A slack or unstressed network can make the tangent singular or indefinite.** `bt01` is singular at its first iteration (section 6). A compressed `linear truss` chord adds negative stiffness across its axis, and a slack tension-only chord adds none at all. Mass and damping in a dynamic step offset both. A preconditioner or factorization that needs a positive definite matrix may not accept either ([linear_solve.md](linear_solve.md), decision L4).
- **FEBio's slope of a point curve is a central difference** (`PointCurve::derive`); the spring law here returns the exact slope of the active segment. They agree to about 1e-7 away from a knot. This is recorded in `nonlinear_spring.py`.
- **A spring curve with `smooth` interpolation is refused**, not approximated. The suite's `di04` uses it; the open mitral input does not.

## 8. Gradients

FEBio has no adjoint, so these points have no FEBio counterpart to follow.

| Point | Statement |
| --- | --- |
| Tangent | Both stiffness blocks are the derivative of the force. `linearize(exact=True)` returns the same blocks as the Newton tangent |
| Parameters | Trusses: material rows (E, v), area, rest length and the reference positions of the two ends per element, under the part name. Springs: one material row and the rest lengths per set, under the set name. All are device arrays listed by `parameters()`, so the existing adjoint and its check cover them with no change |
| Chord tension as an objective | `axial_force(state)` on a tape after `solve_on_tape`. The tension depends on the parameters directly and through the solution; the tape adds the two |
| Smoothness | E ln(lambda) is smooth for lambda above zero. Tension-only springs and the tension-only truss have a corner at the slack point; the smooth tension-only spring does not (decision C9) |
| Chord force on a papillary tip as an objective | `force_on(state, weight)` on a tape after `solve_on_tape`, seeded with a direction. Checked against central differences for the spring chords on a block, with respect to the 14 spring parameters, within 1e-5 relative |
| Which parameter set for springs | The closed form (`tension-only linear spring`: E, `slack_length`) and the three-point curve are the same law. For design variables the closed form is the direct one |
| Not differentiable | The topology of the network (number of branches, insertion points). Those stay parameters of the geometry tool |
| Node positions | Built November 29 for a node that only trusses use, such as a papillary tip or a chord junction: the reference positions of the truss ends are a parameter array, and `anchor_gradient` gives the derivative with the rest lengths kept or following (section 13, G6). Not for a node a shell or a solid uses |
| A parameter on a load curve | The gradient is with respect to the input's value, the curve value at each time step a factor: zero for a chord while it is cut. The curve itself has no gradient. Checked on `cs_linear_springs` (curve values 1 and 2 at the end) against central differences to 1e-6, and the cut truss of `cs_truss_cut` has a gradient of exactly zero (`tests/test_chord_switches.py`) |
| `math` force | The gradient with respect to `scale`; the expression is code and its constants are not parameters |
| Not yet | A misfit to a target surface as an objective (section 9) |

## 9. FINESSE: what it asks of these elements

FEBio FINESSE (Laurence, Sabin, Sulentic, Daemer, Maas, Weiss, Jolley, "FEBio FINESSE: An Open-Source Finite Element Simulation Approach to Estimate In Vivo Heart Valve Strains Using Shape Enforcement", Ann Biomed Eng, DOI 10.1007/s10439-024-03637-3, arXiv 2407.09629) estimates leaflet strains by making a simulation match the valve shape seen in an image. Read from the full text.

| Item | In the paper | Here |
| --- | --- | --- |
| Shape enforcement | A `sliding-elastic` interface with the tension flag between the leaflets and the image-derived target, held as a rigid surface. Traction is the penalty times the gap along the leaflet normal; augmented Lagrangian in the synthetic cases, penalty only in vivo | Not available when this was written. Built since for the case FINESSE's public inputs use: `sliding-elastic` with the tension flag, penalty only, against a fixed rigid surface ([shape_enforcement.md](shape_enforcement.md)). Augmented Lagrangian is not built (decision C10) |
| Chordae in the synthetic targets | Tension-only springs giving 2000 mN between stretches of 1.01 and 1.03 | Readable as a `nonlinear spring` with `measure` stretch, if that is how the inputs write it. The inputs were not seen, so this is not confirmed |
| Chordae when matching an image | Unknown, since they cannot be reconstructed from 3D echo. Emulated by a force on the free-edge nodes normal to the annulus plane (6.0 N in the synthetic sweep), or by prescribing the free-edge motion | A force on a node set is the `nodal_force` term, now with one differentiable value per node. Prescribed motion exists; its values are not yet differentiable (decision B2 of [constraints.md](constraints.md)) |
| Leaflets | quad4 shells, 0.39 mm, isotropic Lee-Sacks, pressure ramp, dynamic with automatic time stepping | As for the valve path: shells, the material and dynamic steps exist |
| Stated limits and plans | Material properties cannot be inferred; chordae are emulated; the authors plan to explore "functional" chordae structures from FINESSE results | The gradients of section 6 are the tool for both |

**What gradients add.** In FINESSE the chordae are a given (a force of chosen size) and the shape is enforced. With chords in the model and the adjoint, they can be unknowns: find the chord lengths, or the forces on the free edge, for which the loaded shape matches the target, and read off the tensions.

**A first exploration.** `examples/chordae/recover_chord_lengths.py`, on the quad4 patch held by four truss chords:

| Step | Result |
| --- | --- |
| Target shape made with the four rest lengths changed by +3, -2, +5 and -3 percent | The four tensions then differ by a factor of 30 |
| Rest lengths fitted to the target positions from the unchanged lengths, L-BFGS-B with adjoint gradients | Misfit reduced by 25 orders of magnitude in 11 evaluations, each one forward run and one adjoint solve |
| Recovered | Rest lengths to 1e-8 relative, tensions to 1e-6 |

This shows the path works end to end, and no more than that. The target is the model's own result, so the fit can be exact. With a target from an image the misfit is a distance to a surface and does not reach zero, and whether chord lengths or tensions are identifiable from shape on a real valve is an open question (a slack chord, for one, leaves no trace in the shape). The unknowns had to be bounded to within 10 percent, because the forward solve had no line search then and failed on the optimizer's first long step. FEBio's line search is in the Newton step since; whether the bounds are still needed has not been tried.

**What a FINESSE-style run would need beyond this note**, in rough order: dynamics; a misfit to a target surface as a kernel output (closest point on a triangle mesh, for which Warp has mesh queries); a sliding-elastic interface with tension against a rigid surface, to reproduce FINESSE itself; prescribed values as differentiable arrays. Dynamics and the interface are built since ([dynamics.md](dynamics.md), [shape_enforcement.md](shape_enforcement.md)); the other two are not.

## 10. Verification

FEBio test suite first (commit `986005f`), then small inputs for what the suite lacks.

| Input | Source | What it exercises | State |
| --- | --- | --- | --- |
| `bt01` | Suite | 59 trusses, static, nodal load | Passes against the suite's stored values. Runs in the tests when `FEBIO_TEST_SUITE` points to a checkout |
| `di01`, `di02` | Suite | A linear spring on hex8 blocks | Pass, the same way |
| `di03` | Suite | Springs, nodal force | Passes on the solution norm, with the line search |
| `di04` | Suite | Nonlinear springs with `smooth` curves | Waits for that interpolation |
| `dy16`, `dy17` | Suite | Trusses, dynamic; `dy17` has body force and mass damping | `dy16` passes: FEBio's 100 steps and 276 iterations (observed equal), solution norm to 1.4e-5 ([dynamics.md](dynamics.md)). `dy17` (1000 steps, constant body force and mass damping on the trusses): FEBio's 1000 steps, solution norm to 2e-8; FEBio ran it with BFGS and took 3208 iterations where Newton takes 3010; with FEBio's value in every area this code takes 3208 as well |
| `ch_chord_slack_tension` | `references/small_problems` | One nonlinear spring from slack into tension | Passes in a run |
| `ch_truss_chords`, `ch_spring_chords` | `references/small_problems`, new | Chord networks on a block: load sharing, three spring types, slack at the start | Pass |
| Tension-only truss | No FEBio counterpart | Checked against the linear truss where both apply, against finite differences, and by its own gradients | Passes. A FEBio comparison needs the material in FEBio (decision C1) |
| `shell_patch_truss_chords` | `references/small_meshes`, new | Trusses sharing nodes with quad4 shells | Passes |
| `vl_fold_truss_chords` | `references/small_problems`, new November 29 | A folded quad4 leaflet with a branched truss network, a junction node, pressure, mass damping, self-contact and a chord in compression, in a dynamic step | Passes against FEBio (section 13, G3). Milestone M1 of the [work plan](work_plan.md) in small; at full pressure it is still to do |
| `ch_spring_zero_lengths` | `references/small_problems`, new November 30 | A spring closed to zero length and a spring of zero rest length: FEBio's outputs where a length is zero | Passes: log data to 1e-10, plot variables to 1e-6 (single precision), inf and NaN where FEBio has them (`tests/test_spring_outputs_and_gradients.py`) |
| `ch_truss_rest_length` | `references/small_problems`, new November 29 | A truss-only network, the FEBio counterpart of changed rest lengths | Passes (section 13, G2) |
| `cs_truss_cut`, `cs_truss_cut_step`, `cs_spring_cut`, `cs_linear_springs`, `cs_spring_math` | `references/small_problems` (`generate_chord_switches.py`), new December 6, against FEBio develop (`febio_dev/`) | A node held by two chords, one of them cut by a curve on `E` (linear and STEP curves) or on `scale` and restored; the two linear springs weakened and restored; a `math` force function | Pass: FEBio's iterations in every time step, logged values to 3e-12 of the largest, CPU and GPU (`tests/test_chord_switches.py`). With the curve on a linear spring's `E` taken to zero, FEBio stops at that time step and so does this code |

The suite inputs are not copied into this repository; the suite has no license file, a question already with Steve in the verification note.

## 11. Reserved

- Built since (December 2, 2026): alpha_f below 1, the length and the axis at interpolated positions ([dynamics.md](dynamics.md), section 12; `ch_truss_chords_rhoi05`, `ch_truss_chords_midpoint`).
- Uniaxial laws with history on these elements (a superelastic strut, say). Built since December 3 for trusses, as the material `superelastic truss` ([nitinol.md](nitinol.md), section 8, stage 4).
- Other discrete materials (`experimental spring`, `discrete composite`, `Hill`, `torsion spring`), and `smooth` and other curve interpolations.
- Springs and trusses attached to rigid bodies. Both FEBio domains also carry rigid rotation.
- Chord rupture and other failure criteria.
- Log names for the truss stretch and the axial force: FEBio has none. The spring variables and `truss stretch` are written in the plot file through the [output registry](output.md), and `discrete element force`, `elongation` and `stretch` in the log. `axial_force`, the chord tension, has no FEBio name and is written outside FEBio's files (section 13, item G1).

## 12. Depends on

The `Term` contract of the run path, the uniaxial family of the material layer, and [dynamics.md](dynamics.md) for mass and mass damping.

## 13. Trusses for chordae: what is next

Proposal, November 29, 2026. Scope decided by MJ the same day (C11): G1 to G4 first, then, on his go-ahead later that day, G5 and G6. All six are built; "What was built" below has what was measured. The additions are described in rows 9 to 10b, 12, 14 and 14f of [deviations.md](deviations.md), section 2, and indexed as A1 to A3, A5, A7, A11 and A12 in [beyond_febio.md](beyond_febio.md), the register of what runs here and is not in FEBio.

**The reading of "for this purpose".** Chordae of the atrioventricular valves modeled as trusses, native chords and ePTFE neochords, for two uses: a closure or repair run whose chords behave as chords do (no compression, a nonlinear response, the tension reported), and a chord's length, size, material and anchor as design variables with gradients, which is what planning a neochord needs. FEBio is followed where it has the feature; where it has none, the addition is a named choice with FEBio's behavior kept as one value.

**What trusses lack today for that**, from the code on `mattjolley/output-registry` at `4d32e4a` and FEBio at `e4df3f8`.

| # | Item | Today | Proposed | Does FEBio have it | Checked against |
| --- | --- | --- | --- | --- | --- |
| G1 | Chord tension in the written results | The axial force N is kept per state (`StateResult.axial_force`) and is written to no file | Write it outside FEBio's files, under a name of our own: a cell array of the VTKHDF file and a data file per truss part. FEBio's plot file is unchanged. Document how a FEBio Studio user gets it from what FEBio writes: N = s A lambda^(-2v), with s the axial `stress`, lambda the `truss stretch` and A the area of the input | No. `stress` and `truss stretch` only, and no log name for either truss quantity (question 3 of [deviations.md](deviations.md)) | The reaction at the fixed apex of `ch_truss_chords` in FEBio's log; the formula against FEBio's plot file of that case |
| G2 | What the outputs mean once a rest length is changed (C3) | `truss stretch`, the spring `stretch` and `elongation` are taken from the rest length array; FEBio takes the node distance. The mass uses the node distance. Nothing tells the reader of a file that a rest length was changed | One rule, stated in the files' report: stretch, elongation and stress are measured from the rest length, since that is what the law sees; `length` is the current length; the mass keeps FEBio's node distance. A row of the coverage report when any rest length differs from the node distance, with the count and the largest change | No for trusses. For springs the same model can be written in FEBio, as a `slack_length` or a knot of the curve | Springs: FEBio with the slack length changed by the same amount. Trusses: a truss-only network in FEBio with its nodes placed at the rest lengths, compared in current positions and stress |
| G3 | A valve-like case with truss chords (milestone M1, passed over) | Trusses are checked on blocks, a clamped shell patch and three suite problems. No case has a branched network with junction nodes, pressure, mass damping, self-contact and chords that go slack | One generated case with all of it, in a dynamic step, small enough for the quick tier, with FEBio's `linear truss` | Yes, all of it | FEBio 4.13.0 on the same input: displacements, truss stress and stretch, iteration counts |
| G4 | Tension-only chords without editing the input, and a smooth form | `tension-only linear truss` exists as a material type that FEBio cannot read. No smooth form for trusses (C9), and `springs="smooth"` does not reach them | A choice of `build_system`, `trusses`: `"febio"` (the default, the input as written), `"tension-only"` and `"smooth"` (with a smoothing strain that must be given), applied to every `linear truss` part and listed in the coverage report | No | Equal to `linear truss` while every chord is in tension (G3's case); central differences of the force; the gradient at the slack point, as for the smooth spring |
| G5 | A nonlinear chord law | `linear truss` only (E ln lambda). Chord tissue has a toe region and then stiffens; the paper names Ogden as the better model (section 3) | A uniaxial law on the `linear-truss` structure (decision C2, option b): incompressible Ogden in uniaxial stress, with FEBio's parameter names | In part. `elastic-truss` takes a solid material, but by our reading its stiffness is unfinished: k = E, the geometric term reads a stress that `Update` never sets, and the length is taken as L0 / lambda (question 7 of [materials.md](materials.md)) | FEBio's Ogden on one hex8 in uniaxial stress with free sides; `elastic-truss` where it converges; central differences |
| G6 | Gradients for chord design | Checked for E, area and rest length of trusses in static steps on small cases, and for the chord springs of the open mitral input through closure. Not for trusses through a dynamic closure, not for the position of an anchor, and the mass does not follow the area | In this order: chord tension and a closure measure with respect to E, area and rest length of every truss through G3's case; the reference position of a node that only trusses use (a papillary tip) as a parameter; mass that follows area | No | Central differences |

Not proposed now: chord rupture, viscoelastic chords, trusses on rigid bodies, alpha_f below 1, the topology of the network as a variable.

**What was built** (November 29; FEBio 4.13.0 from source at `e4df3f8`, no MKL; every test on CPU and on a Quadro RTX 8000).

| Item | Built as | Measured | Test |
| --- | --- | --- | --- |
| G1 | `output/truss_force.py`: a data file per truss part in the layout of FEBio's data files (`write_axial_force`, `--axial-force`), the VTKHDF cell array `axial force` on the same request, and `axial_force_from_febio`. Nothing new in the plot file | The force from FEBio's own plot file of `ch_truss_chords` (single precision) agrees with the force kept here within 1e-6 of the largest; FEBio's four forces balance the 10 N applied to 1e-5 | `tests/test_truss_force_output.py` |
| G2 | `build_system(model, rest_length={part or set: lengths})`, and a row of the coverage report for each part or set whose rest lengths are not the node distances, also when they were changed on the parameter array before a run | Truss-only network with the junction drawn 0.6 mm from FEBio's place and FEBio's lengths as rest lengths: position, stress and stretch equal FEBio's (asserted at 1e-8; the input as FEBio has it agrees to 5e-12). Spring with slack length 0 and a rest length raised by FEBio's slack length: displacements and forces equal FEBio's (asserted at 1e-8), and the elongation is FEBio's less the slack | `tests/test_truss_chordae.py` |
| G3 | `vl_fold_truss_chords` (`references/small_problems/generate_trusses.py`): the folded strip of `sh_self_contact_fold` in a dynamic step of 6 ms with mass damping, 1 kPa of pressure, a trunk, a junction node and two branches from a papillary tip that moves 0.3 mm, and one thin chord from a second tip that FEBio holds in compression. 79 nodes, 60 time steps, 7 s on CPU | With FEBio's value in every area of choice: displacements to 1e-8 of the largest, chord stress to 5e-9, contact area to 3e-11, 761 iterations against FEBio's 762 | `tests/test_truss_chordae.py` |
| G4 | `trusses="tension-only"` and `trusses="smooth"`; the law `smooth tension-only linear truss` (`smoothing_strain`, a band in the logarithmic stretch) | `ch_truss_chords` with `trusses="tension-only"`: FEBio's result to 1e-8. On G3's case the chord FEBio compresses (218 kPa at the end) carries exactly zero and the rest of the network stays within 0.9 percent of FEBio's largest stress. Smooth law: stress within E w / 4 of the tension-only law, stiffness equal to a central difference to 1e-6 E, and at the rest length a gradient with respect to the rest length equal to the central difference, where the tension-only law gives twice it. Not regularized: a free node that only slack chords hold has no stiffness, so a static step is singular there. The coverage row of `trusses=` says so, and a failed step names the nodes (`slack_junctions`) | `tests/test_truss_chordae.py` |
| G5 | The laws `Ogden truss`, `tension-only Ogden truss` and `smooth tension-only Ogden truss` (`materials/models/ogden_truss.py`): tau = sum over j of c_j / m_j (lambda^m_j - lambda^(-m_j / 2)), the uniaxial stress of FEBio's solid `Ogden` for an incompressible bar with its six terms (one term until December 1; the terms an input leaves out take FEBio's defaults and carry nothing), so v is not a parameter and the reported Cauchy stress is tau. The tension-only forms are the law at a ramp of the logarithmic stretch, the construction that gives G4's laws from the linear one, and `trusses="tension-only"` and `"smooth"` reach an `Ogden truss` part too | `ch_ogden_uniaxial`, one hex8 of FEBio's `Ogden` (c1 1000 kPa, m1 20, k 1e8 kPa) taken to stretches of 0.95 and 1.15 with free sides: the truss's force and Cauchy stress agree with FEBio's reaction and sx to 2e-5 of the largest. That is the near-incompressibility of the cube (its volume changes by about 3e-6, which m1 = 20 turns into about ten times that in stress) and not round-off. `ch_ogden3_uniaxial` is the same cube with three terms (c 600, 300, 100 kPa; m 20, 8, -4) and agrees within the same 1e-4. FEBio's `elastic-truss` with the same material was tried once on one truss and did not converge, so it gave nothing to compare with; that input is not stored ([deviations.md](deviations.md), question 16). Stiffness against central differences to 1e-6; a three-truss network in equilibrium with the closed form; gradients with respect to c1, m1, area and rest length against central differences to 1e-6 | `tests/test_ogden_truss.py` |
| G6 | Three pieces. (1) `sensitivity/chord_tension.py`: the gradient of a chord tension at the end of a run with respect to every parameter, the direct dependence on the truss parameters included, through a solve or through the steps of a dynamic run. (2) The reference positions of the ends of a truss as a parameter array, with `move_anchor` and `anchor_gradient` (`elements/line_builders.py`) for a node that only trusses use, the rest lengths kept or following. (3) In a dynamic step the mass of a truss follows its area array, in a run and in the adjoint (`Term.write_mass`), also in the initial accelerations | On `vl_fold_truss_chords` with the smooth contact tier and `trusses="smooth"` (smoothing strain 1e-3), through all 60 dynamic steps: the tension of the trunk chord and the soft contact area with respect to E, the three areas and the three rest lengths of the network, the rest length and area of the flap chord, and the three components of the papillary tip's anchor in both senses, each against a central difference of the whole run at 1e-4 (3e-6 for the trunk's rest length). The step of the difference matters: the chords sit inside the smoothing band, where the tension at the end of a vibrating run is strongly curved in a rest length, and a relative step of 1e-5 gives a difference that is off by 17 percent over 20 steps; it converges to the adjoint at second order, and lengths are stepped by 3e-8. One run takes 4 s on CPU and the reverse sweep under 1 s. On the truss-only network: anchor gradients at a fixed anchor and at the free junction to 1e-5, and, as a dynamic step with a density at which inertia matters, every parameter to 1e-6 with the mass in the gradient of the area, with and without a load at time zero | `tests/test_truss_design_gradients.py` |

Three things met on the way:

- **A branched network whose force passes through zero does not converge in FEBio**, nor should it: with `linear truss` the trunk and branches go into compression and the junction node, held sideways only by tension, buckles. The first three forms of G3's case failed in FEBio 4.13.0 for this reason. The case as kept has the tip pull the network taut, and the one chord that is compressed runs straight between a fixed tip and a shell node. A tension-only law removes the cause, which is one more reason chords need it.
- **At 13.3 kPa on a first, more valve-like geometry FEBio stopped** at the reformation limit with a fixed step of 1e-4 or 5e-5. The case as kept closes the fold by a prescribed motion with 1 kPa of pressure. A closure under full pressure with truss chords needs the automatic time stepper, as the open mitral input has, and is still to do (it is G6's case and milestone M1 at full size).
- **FEBio logs a contact area of zero** when a pressure load names the same surface as the contact interface ([deviations.md](deviations.md), row 8d and question 17).

**Order recommended.** G1 and G2 first: they are small, and they settle what a chord result means before more results are made. Then G3, since every later item is checked on it. Then G4, G5, G6. G5 can move ahead of G4 if the nonlinear response matters more to the lab than slack chords.

**Extent of the gradients.** What "gradients through trusses" covers, in one place. Each cell is the adjoint against central differences of the run on `ch_truss_rest_length` (three trusses to a free junction), for two outputs: a displacement of the junction, and a weighted sum of the axial forces at the end of the run (`chord_tension_gradient`, which adds the direct dependence on the truss parameters). Agreement is 1.5e-7 of the largest gradient of the parameter array or better, on CPU and on CUDA, and the tests hold it at 1e-6 (`tests/test_truss_gradient_table.py`; a few scalars of each parameter in the quick tier, every scalar in the all tier).

| Law | Parameters | Through a static solve | Through dynamic steps |
| --- | --- | --- | --- |
| `linear truss` | E, area, rest length, position of each end, loads | Tested; one truss compressed | Tested |
| `tension-only linear truss` | The same | Tested from a pretension, all taut. At zero strain: one-sided, see below | Tested; one truss slack at the end |
| `smooth tension-only linear truss` | The same and the smoothing strain | Tested; two trusses inside the band, one slack | Tested |
| `Ogden truss` | c1 to c6, m1 to m6, area, rest length, position of each end, loads | Tested; one truss compressed | Tested |
| `tension-only Ogden truss` | The same | Tested from a pretension. At zero strain: one-sided | Tested; one truss slack at the end |
| `smooth tension-only Ogden truss` | The same and the smoothing strain | Tested; two trusses inside the band, one slack | Tested |

- **The corner of a tension-only law.** At zero strain the stiffness jumps, so the gradient there is one-sided: the adjoint gives the taut side. On this network, whose trusses start at zero strain, the static run is solved and its adjoint equals that of the linear truss when all three stay taut. A central difference in a rest length or an anchor position is not available there: the truss made longer starts slack, the junction is left on two unstressed trusses and the step is refused with the node named. Both are tested. The smooth laws exist for this (C9), and for the law alone the two-sided gradient at the rest length is in `tests/test_truss_chordae.py`.
- **A slack truss.** In a static step its parameters have a gradient of exactly zero. In a dynamic run they do not: it carried load earlier in the run, and its mass follows its area.
- **v of the linear laws** does not enter the force, so its gradient is zero. It is a parameter only because FEBio's material has it.
- **An anchor with the rest lengths following** (`anchor_gradient(..., rest_length_follows=True)`) is the chain rule over two of the arrays above and does not depend on the law. Tested on the linear truss through a solve and on the smooth law through the closure (`tests/test_truss_design_gradients.py`).
- **Other cases of the same gradients:** the chord tension on a block and on a shell patch (`tests/test_truss_and_spring_elements.py`), the mass and a body force that follow the area, and the closure with self-contact (`tests/test_truss_design_gradients.py`).
- **Not built:** the density of a truss as a parameter (the mass follows the area only).
- **Refused, with a message that is tested:** `chord_tension_gradient` for a part that is not a truss part (a spring set, for one); `run_gradient` on a static run or with a state missing; `solve_on_tape` inside a tape; a parameter name the system does not have in `check_parameter_gradients`.
- **Springs** (`tests/test_spring_outputs_and_gradients.py`, on `ch_spring_chords`; adjoint against central differences at 1e-5 of the largest gradient of the array, measured 2e-7 or better):

| Law | Parameters | Through a static solve | Through dynamic steps |
| --- | --- | --- | --- |
| `linear spring` | E, rest length | Tested (`tests/test_truss_and_spring_elements.py`) | Tested |
| `tension-only linear spring` | E, slack length, rest length | Tested there; one-sided at the slack length (C9) | Tested, away from the slack length |
| `nonlinear spring`, measure elongation | scale, every point of the curve, rest length | Tested there | Tested |
| `nonlinear spring`, measures strain and stretch | The same; the rest length enters the measure | Tested: the rest length, for the law alone and through a solve | Not tested |
| `smooth tension-only linear spring` (`springs="smooth"`) | E, slack length, smoothing length, rest length | Tested, inside the band | Tested |

- **Not a parameter:** the position of a spring's end. A spring has its rest length as an array, and the reference positions of its nodes are not differentiable; not built.

**What changes without being asked for.** No result of an existing input changes. These do, for a model with a truss part:

- `system.parameters()` has one more array per truss part, `<part>.reference_position`, so a loop over every parameter walks more scalars.
- The mass of a truss, and the row sums a constant body force takes from it, are written from the area array at every update. The values are those of the build until the array is changed.
- `run()` writes the coverage rows `rest length` and `reference position` again when it starts, from the arrays as they then are.
- `run_gradient` adds the term through the mass to the initial acceleration; it is zero unless a mass follows a parameter.
- The command line prints one more line of choices (`trusses`).
- A step that fails with free nodes held only by slack tension-only trusses names them in its message.

The array `axial force` of a VTKHDF file is not among these: it is written only with `--axial-force`.

**Scope.** G1 to G6 are general element features, checked on generated or public inputs: laws, parameters, an output, and the derivative of an output with respect to a truss parameter, as the code has for other parameters. This repository holds no optimizer, no objective for a particular repair and no patient geometry.

**Decisions for MJ.** C12 to C14 are open; the work proceeds on the recommended option of each, which changes nothing in a FEBio file.

| ID | Decision | Options | Recommended |
| --- | --- | --- | --- |
| C11 | Scope and order | All of G1 to G6 in the order above; a subset; another order | **Decided November 29 (MJ): G1 to G4 now**, G5 and G6 after |
| C12 | The chord tension in FEBio's plot file (rule 3 of [output.md](output.md), section 3.5) | (a) Never under a name of our own; outside FEBio's files only. (b) A plot variable named here. (c) Ask the FEBio developers for a variable, then follow | (a) and (c) |
| C13 | The nonlinear law of G5 | Ogden; a stress against stretch curve, as `nonlinear spring` has for force; another published chord law | Ogden first, since FEBio has it to compare with. **Built so on MJ's go-ahead for G5 (November 29), with one term; FEBio's six terms since December 1, with the solids `Ogden` and `Ogden unconstrained` ([materials.md](materials.md))**; the two other options are open |
| C14 | How a rest length is given outside code | (a) In code only, as today. (b) A file beside the input. (c) A tag of our own in the input, which FEBio would refuse | (a) for now |
