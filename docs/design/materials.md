# FEBio-Warp material models: architecture proposal

Draft v0.3, November 24, 2026. For Steve Maas, Jeff Weiss, Ryan Black, the Warp team and the FEBio-Warp team. This version replaces v0.2 and follows Steve's review of pull request 2 and Jeff's earlier comments. The earlier pilot code is no longer the starting point; the question now is what the material layer of FEBio-Warp should be.

**Status, November 27, 2026.** The code was merged to `main` (pull request 2) and has been run on CPU and on a GPU. Its evaluation functions now take `device=None`, Warp's current device, instead of `"cpu"`. The text below is the draft as reviewed, updated where the merge changed a fact.

**Status, November 28, 2026.** Two small additions touch this layer from the chordae work: the spring law `smooth tension-only linear spring`, which is not a FEBio material and is marked so ([trusses_and_springs.md](trusses_and_springs.md), decision C9), and `tangent_scale`: FEBio applies it to the tangent only, so it does not change the solution. Decision T14 (how a scaled Newton tangent sits beside the true one) was built later that day as proposed, option (a): the choice `material_tangent` of `build_system`, `"exact"` by default and `"febio"` for the scaled term, with a row in the coverage report where a model sets it and it is not applied; see the note under the decision table. Since December 1, 2026 the default is `"febio"`: the value an input states is applied, as in FEBio (issue 70). The open mitral input reaches closure with the exact tangent and without `tangent_scale` ([deviations.md](deviations.md), row 3), so the scaled tangent is not needed for that input.

**Status, November 29, 2026.** What the layer holds beyond the draft below, all on `main`: FEBio's `linear spring` and `tension-only linear spring` and the smooth form of the latter (`materials/models/linear_spring.py`); a `tension-only linear truss` law beside `linear truss`, which is not a FEBio material and is reported so (`materials/models/linear_truss.py`); the binding from a FEBio material record to a model, its parameters and its issues for the coverage report (`materials/febio.py`, `bind_material`, which also binds a `solid mixture` of the implemented models; `materials/discrete.py` for truss and spring materials). Uncoupled HGO is read by the binding and reported as not yet supported ("uncoupled; needs a multi-field element"), so a model with it does not run (it runs since November 30, on the three-field solid in its penalty form: [elements.md](elements.md), section 6). The spring and truss laws are described in the [trusses and springs note](trusses_and_springs.md).

**Status, December 1, 2026.** Four solid models were added for patch and vessel materials, FEBio's two forms of each of two laws: `Ogden unconstrained` and `Ogden` (uncoupled), with FEBio's six terms (`materials/models/ogden.py`), and `Fung-ortho-compressible` and `Fung orthotropic` (uncoupled) (`materials/models/fung_orthotropic.py`). The reason is patch planning: Kizilski et al. (Ann Biomed Eng 2025, [doi:10.1007/s10439-025-03870-4](https://doi.org/10.1007/s10439-025-03870-4)) assign a nearly incompressible Ogden material in their mapping and flattening simulations and keep the circumferential and axial responses of a patch apart, for which Fung orthotropic is FEBio's nearest law. What the layer gained with them:

- **Defaults.** A model can record the values FEBio's constructor gives parameters an input may leave out (`param_defaults`), and the binding applies them. Ogden needs it: an input gives the terms it uses and the others are c = 0, m = 1. For the other models a missing parameter is still reported.
- **Checks across parameters.** `param_checks` holds what FEBio tests in `Validate()` (Fung: v12 <= sqrt(E1 / E2) and its two companions), and `ParamRange` has FEBio's `FE_RANGE_NOT_EQUAL` (the Ogden exponents).
- **Principal stretches with an exact adjoint.** Ogden's stress is a sum over the eigenvectors of b. A tape through the eigenvectors of `wp.eig3` loses a term where two stretches are equal, which is the undeformed state and every equibiaxial one. `materials/spectral.py` returns the same stress with the closed-form derivative as a custom adjoint, so gradients through the stress hold there too (measured: 1e-10 against central differences on states with two and three equal stretches; 1e-2 before). This is our own and changes no forward value.
- **One Ogden for solids and chordae.** The `Ogden truss` is the uniaxial stress of the same energy; it now has the same six terms and parameter names (`materials/models/ogden_truss.py`).
- **Evidence.** FEBio's closed forms, transcribed independently in `tests/febio_closed_forms.py`: stress and tangent to 1e-14 over 66 states. FEBio runs with the pinned build: ten stored material-point inputs to 1e-10, at the point and through the run path, the uncoupled ones on the three-field solid. Every parameter set of the FEBio suite for the four types (nine sets). FEBio's tangents for all four are the exact derivative of the stress (central differences, 1e-9).
- **One difference from FEBio, below what a comparison sees.** FEBio sets two eigenvalues of b equal when they differ by less than 1e-12 and evaluates the Ogden stress at the corrected values. Here the tangent decides its branch on the corrected values, as FEBio does, and the stress and energy use the values as computed, because a corrected value would send the adjoint of one principal stress to another eigenvalue.

**One fiber family in a ground substance, and the rest of prestrain (December 2, 2026).**

- **`trans iso Mooney-Rivlin` and `coupled trans-iso Mooney-Rivlin`** (`models/trans_iso_mooney_rivlin.py`): Mooney-Rivlin plus one fiber with an exponential toe and a linear continuation (`FEFiberExpLinearUC`; `FECoupledTransIsoMooneyRivlin`). The uncoupled form's fiber is n0 = Q f like the fiber materials; the coupled class applies no axes to its fiber, as in FEBio. Where c3 = 0 the uncoupled form takes FEBio's substitute for it. `<active_contraction>` is not read.
- **The fiber energy** is the integral of the fiber stress over the stretch, evaluated by a 32-point Gauss-Legendre rule over the toe and in closed form beyond it, in place of FEBio's exponential integral. In the coupled class FEBio's energy beyond `lam_max` leaves out the energy of the toe, a constant, so it jumps there; ours does not ([deviations.md](deviations.md), row 8j). No stress depends on it. The loop is written as two loops of 16 because Warp unrolls a loop of up to 16 passes and a sum carried through a loop that is not unrolled has no correct adjoint (seen as a wrong gradient with respect to `lam_max`).
- **`<fiber type="local">n1,n2</fiber>`** gives the unit vector from node n1 to node n2 of each element (`FELocalVectorGenerator`). It is filled per part with the other per-element fields (`element_maps`), also for a fiber inside a mixture or a prestrain material. A map inside a mixture, refused until now, is read the same way.
- **The prestrain generator `in-situ stretch`** (`FEInSituStretchGradient`): Fp = lam A + li (I - A) along the fiber of the child, li = 1 / sqrt(lam) when isochoric. It is a prestrain gradient F0 with ramp 1, so the binding builds F0 per element from the stretch (a number, or a map) and the fiber, and `prestrain.py` is unchanged. FEBio divides the density by det Fp; here that is reported and not done (it matters only with inertia or a body force).
- **Evidence** (FEBio 4.13.0 at `e4df3f8`): closed forms to 1e-12 and the conformance checks; five material-point inputs, stress and tangent to 1e-10 and 1e-9 through the run path; `ps_in_situ_block` and `ps_in_situ_uncoupled_block`, displacements and stresses to 1e-9; suite problems `fi02`, `fi04`, `fi08`, `ps01` and `ps03` with FEBio's steps and iterations.
- **The `prestrain` and `in-situ stretch` constraints** (`FEGPAConstraint`, `FEInSituStretchConstraint`) are built as a piece of their own: [prestrain_constraints.md](prestrain_constraints.md). After a converged step they replace the prestrain correction at every integration point and the step is iterated again. Suite problems `ps02` and `ps04` take FEBio's 15 iterations.

**Leaflet and patch materials (December 2, 2026).** Ten more FEBio solid types, a second kind of mixture, and the mixture's own axes:

| FEBio type | File | Form | Checked against FEBio |
| --- | --- | --- | --- |
| `Mooney-Rivlin`, `coupled Mooney-Rivlin` | `models/mooney_rivlin.py` | uncoupled; coupled | closed forms; material-point inputs; seven suite problems |
| `Veronda-Westmann`, `coupled Veronda-Westmann` | `models/veronda_westmann.py` | uncoupled; coupled | closed forms; material-point inputs |
| `Arruda-Boyce` | `models/arruda_boyce.py` | uncoupled | closed form; material-point input |
| `Yeoh` | `models/yeoh.py` | uncoupled | stress as the others; tangent see below |
| `fiber-exp-pow`, `fiber-pow-linear` | `models/fiber.py` | coupled | closed forms; material-point inputs, alone and in a `solid mixture` |
| `fiber-exp-pow-uncoupled`, `fiber-pow-linear-uncoupled` | `models/fiber.py` | uncoupled | closed forms; material-point inputs in an `uncoupled solid mixture` |
| `uncoupled solid mixture` | `compose.py` | uncoupled | material-point inputs |

- **The uncoupled laws in (I1, I2)** share one stress and one tangent (`invariant_dev_stress_and_tangent`), which is what `FEMooneyRivlin`, `FEVerondaWestmann` and `FEArrudaBoyce` each write out.
- **Yeoh's tangent** is the one place that is not FEBio's. `FEYeoh::DevTangent` has 2 W11 / J where the derivative of `FEYeoh::DevStress` has 4 W11 / J. The model has the derivative, which the adjoint needs. FEBio's logged tangent equals ours plus exactly that difference, to 1e-10 (`mp_yeoh_uniaxial`, `mp_yeoh_general`); the stress agrees as for the others. [deviations.md](deviations.md), row 8i and question 24.
- **A fiber** is n0 = Q f: f from the material's `<fiber>` property (`vector` or `angles`), Q the frame the fiber sits in. Both are geometry fields (`mat_axis`, `fiber`) and carry gradients. FEBio reads no `mat_axis` on a fiber material itself (it refuses the input), so Q comes from the mixture or from the element, and the binding reports a `mat_axis` given on the fiber.
- **The tension switch** is FEBio's, with its thresholds: `fiber-exp-pow` switches stress and tangent on at In - lam0^2 >= machine epsilon and the energy at >= 0; with mu > 0 the stress jumps there, as FEBio's does. With beta = 2 the tangent jumps there too. Nothing is smoothed; a smooth form would be an addition and is not built.
- **On shells** an uncoupled material runs on FEBio's `three-field-shell`, with one pressure per element (December 4, 2026; decision E7 of [elements.md](elements.md)): where the `ShellDomain` names it, and on quad4 without a type, as FEBio's default. On `elastic-shell`, FEBio's default for tri3, FEBio takes U'(J) at each point, which locks; that is refused (question 34 of [open_questions.md](open_questions.md)). The six uncoupled materials a patch could use agree with FEBio on the tri3 sheet (`tests/test_shell_materials.py`).
- **`uncoupled solid mixture`** sums the deviatoric parts of uncoupled solids and has a bulk modulus and pressure model of its own; the k of a solid is carried and not read, as in FEBio, and may be left out. A coupled solid inside it, which FEBio also takes, is refused.
- **A mixture's own `mat_axis`** is composed with the axes of each solid, Qp Q (`FEMaterial::GetLocalCS`), for both kinds of mixture. Per-element axes on a mixture are still refused.
- **Evidence** (FEBio 4.13.0 at `e4df3f8`, CPU and a Quadro RTX 8000): FEBio's closed forms for stress and tangent to 1e-12 and the conformance checks for all ten (`tests/test_material_interface.py`), every parameter set the suite uses for the six isotropic laws (29 of `Mooney-Rivlin`); sixteen material-point inputs, stress and tangent at ten states to 1e-10 at the point and to 1e-9 through the run path, the uncoupled ones on the three-field solid; suite problems `mi03`, `mi09`, `mi26`, `mi27`, `mi30`, `tu01` and `tu02` with FEBio's steps and iterations ([verification.md](verification.md)).
- **Not carried over:** `Arruda-Boyce unconstrained`; the other fiber laws (`fiber-exp-linear`, `fiber-NH`, `fiber-exp-pow-linear`, ...); `continuous fiber distribution`; damage and viscoelastic wrappers, which most suite inputs with fibers use.

**History at the integration points (December 2, 2026).** The first solid material with history, and the mechanism under it. It is built for Warp and checked against FEBio where FEBio has the same thing.

- **Why now.** A superelastic law for device frames, damage and viscoelasticity all need variables kept at each integration point from one time step to the next. FEBio has no superelastic material, so that law will have no FEBio reference; the mechanism it stands on can have one. FEBio's `viscoelastic` is the law that puts the mechanism under FEBio's eyes.
- **The contract** (`materials/history.py`, `HistoryModel`): one pure function, `update(F, g, p, committed, dt) -> (sigma, c, trial)`. `committed` is the state of the point at the last converged time step and is only read; `trial` is the state of the iterate; `c` is the consistent tangent. It is the contract of the uniaxial models with F in place of an axial strain and with the step size. FEBio writes its point data in place inside `Stress`; here nothing is written in place, so the function runs in parallel, a converged State can be evaluated again, and a tape can follow d(sigma)/d(committed) and d(trial)/d(committed), which a reverse sweep over steps will carry.
- **In the element** (`elements/brick_domain.py`: hex8, penta6, and the quad4 and tri3 shells): two arrays, one row per integration point. `update` reads `committed` and writes `trial`, at every iterate from the same committed array. When a time step converges (`Term.commit`, which the Newton loop already called) the trial array becomes the committed one and a new trial array is taken. A time step that is cut leaves the committed array alone, so `rollback` has nothing to do. FEBio copies current to previous at the start of the next time step (`FEMaterialPointData::Update`); every evaluation sees the same values either way.
- **In the State.** A converged State holds references to the history its time step started from and the one it ended with (`State.history`); the second is the first of the next State, and neither array is written again. An `update` with such a State reads the history it started from, wherever the domain has moved on to. A perturbed or taped copy of a State is made with `State.at(u)`, which keeps the history; the tangent check and the sweeps use it, so a later reverse sweep starts from States that can be evaluated again.
- **Restart.** The committed history is in the restart record of every State (`Term.restart_data`), so `run(system, start=state)` continues with it.
- **`viscoelastic`** (`materials/viscoelastic.py`, `FEViscoElasticMaterial`): S = g0 Se + sum g_i H_i with H_i = exp(-dt / t_i) Hp_i + h_i (Se - Sep), h_i = (1 - exp(-dt / t_i)) / (dt / t_i), around any coupled solid model here; the tangent is the child's times g0 + sum g_i h_i, which is the exact derivative. The state is Se and one H per term. The model keeps the terms up to the last whose coefficient is not zero (FEBio carries six); a time step of size zero gives zero stress, as in FEBio.
- **Evidence** (FEBio 4.13.0 at `e4df3f8`; `tests/test_viscoelastic.py`): two material-point inputs with the deformation ramped and held, and ramped and taken back (`ve_neo_hookean_point`, `ve_three_terms_point`), stress and tangent at ten states to 1e-10 at the point and to 1e-9 through the run path; two blocks of 12 hex8 with free sides, one stretched and held and one under a held force (`ve_block_relax`, `ve_block_creep`), displacements and stresses at every state to 1e-9; the creep block with four times the force, FEBio's time stepper and six reformations allowed (`ve_block_creep_cut`), where FEBio fails two time steps and cuts them: the same two failures here, FEBio's 16 time steps, and its displacements and stresses to 1e-8, which a history kept from a failed attempt would not give; suite problems `ma05` and `ma06` with FEBio's steps, iterations and norm ([verification.md](verification.md)). Without FEBio: the update against a NumPy transcription of FEBio's recurrence to 1e-13; a hold taken in one time step against the same in 200; the assembled tangent against differences of the residual at a state of the relaxation (1e-7); an attempt that is dropped; a State evaluated again; a restart; tape gradients of one update with respect to the parameters, F and the committed history against central differences (1e-6).
- **Gradients.** The reverse sweep over the steps of a run carries the sensitivity of the history (`run_gradient`; [sensitivity.md](sensitivity.md), section 7, "Through material history"), checked against differences of runs. The forward sweep (`run_sensitivity`) carries it too. The adjoint and the forward sensitivity of one state refuse a part with history.
- **Not built.** History on tet4 (the coverage report refuses the combination: tet4 runs on the dedicated kernels by default since December 2, 2026, but has no FEBio comparison with history yet, and the `warp.fem` route has no history) and on the three-field solid, so `uncoupled viscoelastic` is not read. `equilibrate` (solving again at a State after a parameter change) refuses a part with history: the solve would be one more time step of the history, of a size the State does not give. FEBio's `g0` as a map.

**Prestrain (December 1, 2026).** `materials/prestrain.py` is FEBio's `prestrain elastic` and `uncoupled prestrain elastic`: the child material under `<elastic>` evaluated at F Fp, with Fp = (1 - ramp) I + ramp F0 from the generator `prestrain gradient`. It is built from the child's functions when the kernel is compiled, as a solid mixture is, so it wraps any solid model here. `ramp` is a float parameter (an input may put it on a load curve); F0 is a geometry field of nine numbers, the identity by default, constant from the input or one matrix per element from `<ElementData data_type="mat3">`, the way FEBio's mapped parameter reads it. Both carry gradients, so the sensitivity of a result to the prestretch is available.

- **The uncoupled form** returns the child's deviatoric stress at F Fp, and the volumetric part is the wrapper's own bulk modulus and pressure model at the J of F, as `FEUncoupledMaterial` adds it. The three-field solid does exactly that with no change.
- **Density** is the input's divided by det Fp, as in FEBio. It is one number of the material here, so a prestrain that changes volume with its ramp on a load curve, or with F0 as a map, is reported and not run.
- **Energy.** FEBio defines no strain energy for these two materials. Here it is the child's at F Fp divided by det Fp, the energy per reference volume of the mesh, of which the stress is the derivative. It changes no stress.
- **Evidence** (`tests/test_prestrain.py`, FEBio 4.13.0 at `e4df3f8`, CPU and a Quadro RTX 8000): three material-point inputs (around neo-Hookean, around `Fung-ortho-compressible` with rotated axes and ramp 0.6, and the uncoupled form around `Ogden`), stress and tangent at ten states to 1e-10, and through the run path to 1e-9; `ps_block_held`, twelve hex8 held at both ends with F0 as a map and the ramp on a load curve, displacements and stresses at every state to 1e-9. The wrapper equals the child at F Fp to round-off; tape gradients with respect to the ramp, the child's parameters, the deformation and F0 agree with central differences to 1e-6; the adjoint of a run with respect to the ramp does as well.
- **Not carried over** on December 1: the generator `in-situ stretch` (added December 2, above) and the `prestrain` constraint (`FEGPAConstraint`), which the suite's `ps02` and `ps04` use.

**Layout.** This note follows the layout of the design set: a flow diagram, what has been explored, and decision points with options and a proposal ("Initial explorations" and "Decision points" below). The [design overview](overview.md) shows where it sits, [remaining areas](remaining_areas.md) lists every decision by reviewer, and the [work plan](work_plan.md) says what depends on it.

## For reviewers

**In brief.** Materials follow FEBio's structure (typed parameters with ranges, separate material axes and fibers, solid mixtures, the uncoupled split, history), expressed so that Warp compiles each material tree into one kernel. Four coupled solid models are implemented and checked against FEBio's source and against every parameter set the FEBio test suite uses for them. Added on November 25 for the valve and TPVR inputs: the chordae spring, the linear truss law, and the deviatoric part of uncoupled HGO. Gradients are tested for every model. The first checks were run on CPU; since November 27 the tests of this layer also run on a GPU. The solid models and the spring have since been compared with FEBio runs, through the small problems of the verification draft (pull request 4): stress and tangent, and the spring force, agree to the 12 digits FEBio prints.

**Where to look.**

| To review | Read |
|---|---|
| The design and what was decided | this document |
| What a model looks like next to its FEBio source | `src/febio_warp/materials/models/hgo_unconstrained.py` |
| The interface, parameter ranges, failure rule | `materials/model.py`, `materials/status.py` |
| Mixtures | `materials/compose.py` |
| An uncoupled model (deviatoric part only) | `materials/models/hgo_uncoupled.py` |
| Chordae spring and truss law | `materials/models/nonlinear_spring.py`, `materials/models/linear_truss.py`, `tests/test_material_springs.py` |
| FEBio's fourth-order tensor helpers for 6x6 storage | `materials/voigt.py` |
| The checks every model passes | `materials/conformance.py`, `tests/test_material_interface.py` |
| FEBio closed forms used for comparison (test-only) | `tests/febio_closed_forms.py` |
| Use by an element, and inside `warp.fem` | `tests/test_material_element_consumer.py`, `tests/test_material_warp_fem.py` |

**Most useful feedback.** The questions at the end are grouped by reviewer. Each was checked against the FEBio source, the FEBio test suite, the Warp source and documentation, or the project papers before being asked, and what we found is stated with it. The two that most affect what is built next are 1 (composition at kernel build time) and 2 (geometry fields for fibers).

## At a glance

How a FEBio material becomes one Warp kernel, and who uses it.

```mermaid
flowchart TB
    feb(["FEBio material block<br/>type, parameters, mat_axis,<br/>fiber, nested solids"])
    feb --> floats["<b>Float parameters p</b><br/>FEBio tags and ranges<br/>array by region,<br/>differentiable"]
    feb --> options["<b>Options</b><br/>integers, flags,<br/>enumerations<br/>for example<br/>pressure_model"]
    feb --> geom["<b>Geometry g</b><br/>material axes<br/>and fibers<br/>named fields<br/>per point"]
    feb --> dens["Density<br/>on the Material, for domains"]
    options --> compose["<b>Composition in Python,<br/>before compilation</b><br/>model functions, solid_mixture,<br/>uncoupled split"]
    compose --> kernel["<b>One compiled kernel<br/>per material tree</b><br/>no branch on material type"]
    floats --> kernel
    geom --> kernel
    kernel --> elem["Element kernels<br/>Cauchy stress and<br/>6x6 tangent"]
    kernel --> fem["warp.fem integrands<br/>first Piola stress and<br/>tangent action"]
    kernel --> mfem["MFEM exchange<br/>Cauchy stress and<br/>tens4ds tangent"]
    kernel -.-> tape["wp.Tape<br/>gradients to p, F and g"]
```

What happens at one material point in a launch, and how a failure reaches the solver.

```mermaid
flowchart TB
    start(["Point: F, g, p, committed history"]) --> jcheck{"J > 0 ?"}
    jcheck -- no --> bad["Write status: failed<br/>write zeros"]
    jcheck -- yes --> eval["Evaluate the model<br/>energy, cauchy, tangent action<br/>or stress_and_tangent in one pass"]
    eval --> finite{"Result finite ?"}
    finite -- no --> bad
    finite -- yes --> write["Write stress, tangent<br/>and trial history"]
    bad --> host["Host reads the worst status<br/>after the launch"]
    write --> host
    host -- any failure --> cut["Treat as FEBio treats its exception:<br/>reject the step, discard trial history"]
    host -- all good --> conv["On convergence:<br/>swap trial history in"]
```

| Model kind | Input to output | Used by | Models so far |
|---|---|---|---|
| Solid | F to energy, Cauchy stress, tangent | Solid and shell elements | Neo-Hookean, isotropic elastic, isotropic Lee-Sacks, HGO unconstrained, HGO uncoupled (deviatoric part) |
| Solid with history | F, committed history and step size to Cauchy stress, tangent, trial history | hex8, penta6 and shell elements (the brick domain) | Viscoelastic (FEBio's `viscoelastic`) around any coupled solid |
| Uniaxial | Axial strain and committed history to stress, tangent, trial history | Chordae springs, trusses, beam fibers | Nonlinear spring (point or `math` force function), linear and tension-only linear springs, linear truss, tension-only linear truss, superelastic nitinol (interface only) |
| Schedule on a parameter | Time to parameter value | Any model | Effective-modulus nitinol (step curve on E); a chord cut or switched on by a curve on a truss's or spring's `E` or `scale`, as a factor array beside the parameter rows ([trusses_and_springs.md](trusses_and_springs.md), section 5) |

## Recommendation

Adopt FEBio's way of structuring materials, and keep the list of implemented models short.

- **Structure: follow FEBio.** Parameters of several types with range checks, material axes and fibers as separate properties, nested materials (solid mixture), the uncoupled split, and history. These are what make FEBio's library extensible, and Steve's review shows where a flat design would run out.
- **Mechanism: build the structure when the kernel is compiled.** FEBio composes materials from objects at run time. Warp kernels cannot dispatch at run time, but the same composition can be done once, in Python, before compilation. The result is a single kernel with no branching on material type.
- **Differentiability is tested, not assumed.** Every model is checked for reverse-mode gradients of energy and of stress, with respect to parameters, deformation gradient and geometry. Two errors of ours were found this way and fixed.
- **Catalog: only what the first projects need.** Valve closure and repair, and nitinol device deployment. Fluids, biphasic and multiphasic materials, reactive and growth models stay in FEBio.
- **Use what Warp already has.** The models are plain Warp functions and run unchanged inside `warp.fem`, which already provides meshes, spaces, quadrature and sparse assembly.
- **Evidence: the FEBio test suite.** Every model is tied to FEBio source and to the parameter sets the suite uses. The verification harness is proposed separately because it applies to elements, contact and solvers as well.

## Response to the review

| Steve's point | What this draft does |
|---|---|
| 1. Models exist in several representations | Reference formulas moved to `tests/febio_closed_forms.py`, test-only. The pilot files (`lee_sacks.py`, `neo_hookean.py`, `stvk.py`) have since moved to `pilots/` on `main`; here they serve only as an independent comparison in `tests/test_material_interface.py`. |
| 2. Parameters are floats only | Three kinds of parameter, by what they do. Floats stay in the parameter array, with FEBio's range checks applied when they are packed. Integers, flags and enumerations (for example `pressure_model`) select code, so they are options fixed when the kernel is built. Vectors and frames are geometry (row 5). |
| 3. Density | A property of the `Material` object, read from the input file and available to domains. It never enters a constitutive kernel. |
| 4. Tangent action versus full tensor | Measured, and Steve's concern holds for a representative material. For HGO, stress plus six tangent actions took 191 ms per million points on CPU; one pass that shares intermediates took 89 ms, with identical results. A model can now supply `stress_and_tangent`, returning the Cauchy stress and the 6x6 together, written with helpers that mirror FEBio's `dyad1s` and `dyad4s`. The action stays for matrix-free use and as the fallback, and the two are compared in the tests. The same holds one level up: inside `warp.fem`, a tangent form that uses the stored one-pass result assembled in about 210 to 260 ms, against about 650 ms for a form that calls the action (see Relation to warp.fem). A GPU measurement is still needed. |
| 5. Nested materials and fibers | `solid_mixture` composes models and nests. Fibers are named fields of a per-point geometry vector, separate from the material axes; a model declares the fields it needs, and a material can have several. Continuous fiber distributions are not designed yet. |

## Architecture

### Inputs

A constitutive model is a set of pure functions of four inputs at one material point.

| Input | Holds | FEBio counterpart |
|---|---|---|
| `F` | Deformation gradient | `FEElasticMaterialPoint::m_F` |
| `g` | Geometry vector: material axes, fiber directions and other reference-configuration data, in named fields declared by the model | `mat_axis`, `fiber` and other valuators, evaluated once at setup |
| `p` | Float parameters, FEBio tag names, with ranges | `FEParamDouble` with `FE_RANGE` validators |
| `state` | History variables, committed and trial | Material point data with `Init` and `Update` |

`p` is an array indexed by region, so a value can differ by region or element (FEBio's mapped parameters), can change in time (FEBio's load curves, as one array update per step), and can carry gradients. Material axes from two vectors are built as `FEMat3dVectorMap` does.

### What a solid model returns

The quantities a FEBio material returns, in the current configuration.

```
energy(F, g, p)                     -> scalar       energy per reference volume
cauchy(F, g, p)                     -> 3x3          Cauchy stress
spatial_tangent_action(F, d, g, p)  -> 3x3          c : d for symmetric d
stress_and_tangent(F, g, p)         -> (3x3, 6x6)   optional, one pass, FEBio tens4ds order
```

A model can be written in this form, close to the FEBio source, or from its energy in the reference frame. First Piola stress stays available on every model for gradient checks and for MFEM.

### Composition

- **Solid mixture.** `solid_mixture(name, [(label, model), ...])` returns a model whose energy, stress and tangent are the sums of its children, as `FEElasticMixture` does. Each child reads its own slice of `p` and `g`. Names and parameter ranges are prefixed by label (`ground.E`, `fiber1.fiber`), matching nested XML. Mixtures nest, and keep the one-pass tangent when every child has one.
- **Uncoupled.** An uncoupled model supplies its deviatoric functions only. `volumetric.py` provides `U`, `U'` and `U''` for FEBio's four pressure models. A multi-field element combines them. Following Jeff, they are not summed in a displacement element, and coupled models are the default.
- **Later, same mechanism:** mixture weights, damage and viscoelastic wrappers. (Uncoupled mixtures were built on December 2, 2026.)

### Failure inside a kernel

FEBio throws on a non-positive Jacobian and the solver cuts the step. A kernel cannot throw. The rule here (`status.py`): every kernel that evaluates a material writes one status code per point. It checks J before calling the material, so materials may assume J > 0; a non-finite result is reported and zeroed instead of written; the host reads the worst status after the launch and treats any failure as FEBio treats its exception. A failed point does not affect other points in the same launch. Treating a non-finite result like a negative Jacobian matches FEBio, which retries the step when the residual or solution norm is not a number (`NANInResidualDetected` and `NANInSolutionDetected`, caught in `FECore/FEAnalysis.cpp`).

### Model kinds

- **Solid:** a function of F. Used by solid and shell elements.
- **Uniaxial:** axial strain to axial stress, with history: `update(strain, p, committed) -> (stress, tangent, trial)`. Used by the fibers of a beam cross-section, trusses and chordae. The trial array is swapped in on convergence and discarded on a rejected step. The chordae spring and the truss law are uniaxial models without history: for the spring the "strain" is FEBio's deformation measure and the "stress" is the force; for the truss they are the logarithmic stretch and the Kirchhoff stress.

## Library for the first projects

| Model | FEBio type | Used for | Status |
|---|---|---|---|
| Neo-Hookean | `neo-Hookean` | Device (level 1), compression tube | Implemented |
| Isotropic elastic | `isotropic elastic` | Device (level 1, alternative), patch | Implemented |
| Isotropic Lee-Sacks | `isotropic Lee-Sacks` | Valve leaflets | Implemented |
| HGO, unconstrained | `HGO unconstrained` | Outflow tract wall, coupled form | Implemented |
| Nitinol, effective modulus | `isotropic elastic` with a step load curve on `E` | Published TPVR device model | Implemented |
| Nitinol, superelastic, uniaxial | none | Beam-element devices | Shell: interface and tests in place, law to be refined later |
| HGO, uncoupled | `Holzapfel-Gasser-Ogden` | Outflow tract as published | Runs on the three-field solid of hex8 and penta6, penalty form ([elements.md](elements.md), section 6) |
| Ogden, unconstrained | `Ogden unconstrained` | Silicone and soft-tissue patches and vessels, coupled form | Implemented (December 1), FEBio's six terms |
| Ogden, uncoupled | `Ogden` | The same, nearly incompressible, as patch planning uses it | Runs on the three-field solid, as uncoupled HGO does |
| Fung orthotropic, compressible | `Fung-ortho-compressible` | Orthotropic patch tissue (pericardium, arterial wall), coupled form | Implemented (December 1) |
| Fung orthotropic, uncoupled | `Fung orthotropic` | The same, nearly incompressible | Runs on the three-field solid |
| Prestrain | `prestrain elastic`, `uncoupled prestrain elastic`, with the generator `prestrain gradient` | A vessel held at an axial prestretch; any tissue under strain in the configuration it was meshed in | Implemented (December 1) around any solid model above; F0 constant or one matrix per element |
| Chordae spring | `nonlinear spring` | Valve and patch chordae, tension only | Implemented |
| Linear springs | `linear spring`, `tension-only linear spring` | Chordae with the slack length and the stiffness as parameters | Implemented, with a smooth form of the second that is not a FEBio material ([trusses and springs note](trusses_and_springs.md)) |
| Linear truss | `linear truss` | Chordae as trusses, which is current practice in the lab's valve models | Law implemented, and used by the truss domain, with a tension-only form that is not a FEBio material, and an `Ogden truss` law for the nonlinear response of chordae (the uniaxial stress of the Ogden solids above, with the same six terms), also not a FEBio material and checked against FEBio's solid `Ogden` in uniaxial stress ([trusses and springs note](trusses_and_springs.md), section 13) |

Deferred until a project needs them: the other prestrain generators (`in-situ stretch`) and FEBio's `prestrain` constraint, FEBio's membrane materials (`wrinkle Ogden`, `elastic membrane`: registered in FEBio 4.13.0, in no suite input, and read by no domain we found, so a port would have nothing in FEBio to be verified against), anisotropic Lee-Sacks, fiber components and continuous fiber distributions, a three-dimensional superelastic law.

## Nitinol at two levels

**Level 1, effective modulus.** The model in Zelonis et al. (arXiv 2507.06337) and the sensitivity study (arXiv 2601.05410): an elastic solid with a step load curve on Young's modulus between compression and release. With parameters in an array this needs no constitutive code. `effective_modulus_nitinol` pairs an existing elastic model with a schedule. It has no hysteresis and no plateau.

The paper's text gives the law as isotropic elastic and its Table 1 as neo-Hookean, and does not print the load curve. The six open input files in the FEBio model repository (files 3598 to 3603) settle both, and agree with each other:

- The frame is `isotropic elastic` with E = 4.0e7, v = 0.33 and density 6.45e-6. The two crimping tubes are `neo-Hookean` shells with the same constants and no load curve.
- The load curve on E is a STEP curve through (0.998063, 1) and (1, 0.75) with constant extension. By FEBio's step rule (below) E is 4.0e7 through t = 0.998063 and 3.0e7 after it.
- The vessel is `Holzapfel-Gasser-Ogden` (uncoupled) with the published constants, k = 1500, `pressure_model` set to `default`, and material axes given per element as mesh data.

`published_tpvr_frame` returns the frame material exactly as in those files.

**Level 2, superelastic, for beams: a shell for now.** What is in place is the interface a superelastic law plugs into: a uniaxial model with committed and trial history, a consistent tangent, and gradients through the history. It carries a simple law (one internal variable, linear kinetic rules of the kind in Auricchio and Taylor, 1997) so the interface can be exercised. Refining the law is separate, dedicated work and is not attempted here. It should not be used for device results. Since December 2, 2026 it also runs on trusses, as the material type `superelastic truss` (not a FEBio type): the truss domain keeps committed and trial state per truss (`elements/point_history.py`), a wire pulled through a whole loop in a run reproduces the law's own integration, and both sweeps carry its history (`tests/test_truss_history.py`; [nitinol.md](nitinol.md), stage 4). Its equations have since been put beside their sources, and a second law with two moduli and different tension and compression stands beside it (`tests/test_superelastic_against_paper.py`; [nitinol.md](nitinol.md), stage 5). FEBio has no shape-memory material, and adding one there is deferred, so verification will rest on the primary papers and published uniaxial data.

## What has been checked

52 tests run on CPU and, since November 27, on a GPU (a workstation with two Quadro RTX 8000 (Warp 1.19.0, driver 580.82.07)): all pass on both, and the test that compares CUDA with CPU skips only where there is no CUDA device. The GPU run found that the gradient checks of `check_model` had been skipped on CUDA; they now run there and pass. The timings in this note are CPU timings and have not been repeated on a GPU. The comparisons with FEBio in pull request 2 are against closed forms transcribed from its source. Comparisons with FEBio runs are in the verification draft (pull request 4): one hexahedron under FEBio's `prescribed deformation` condition, with FEBio's logged stress and tangent stored as the reference. Neo-Hookean, isotropic elastic, isotropic Lee-Sacks, HGO unconstrained and HGO uncoupled (both HGO forms with material axes in and away from the global frame) agree with those runs to about 1e-12 in both, on twelve cases.

**Models against the FEBio source, and their derivatives** (relative error over 66 deformation states, FP64):

| Check | HGO unconstrained | Neo-Hookean | Isotropic elastic | Isotropic Lee-Sacks |
|---|---|---|---|---|
| Cauchy stress vs FEBio closed form | 9.8e-16 | 8.8e-16 | 5.7e-16 | 1.0e-15 |
| 6x6 spatial tangent vs FEBio closed form | 6.4e-16 | 7.4e-16 | 3.2e-16 | 6.9e-16 |
| One-pass tangent vs six tangent actions | 8.0e-17 | 0.0e+00 | n/a | 4.9e-17 |
| Stress vs finite difference of energy | 3.1e-10 | 3.5e-10 | 2.7e-10 | 2.3e-10 |
| Tangent vs finite difference of stress | 1.8e-10 | 3.2e-10 | 2.9e-10 | 2.0e-10 |
| Objectivity | 2.1e-15 | 9.7e-16 | 4.8e-16 | 9.7e-16 |
| Tape: energy gradient w.r.t. parameters | 5.4e-10 | 3.9e-11 | 3.6e-10 | 2.0e-10 |
| Tape: stress gradient w.r.t. parameters | 9.6e-11 | 1.9e-11 | 1.1e-10 | 6.8e-09 |
| Tape: stress gradient w.r.t. F | 3.9e-10 | 1.2e-10 | 1.1e-10 | 1.1e-10 |
| Tape: energy gradient w.r.t. material axes | 1.7e-09 | n/a | n/a | n/a |
| FP32 vs FP64 stress | 4.8e-07 | 3.5e-07 | 2.9e-07 | 2.1e-07 |
| Stress vs pilot implementation | n/a | 1.2e-16 | 0.0e+00 | 4.3e-16 |

**Against the FEBio test suite's own parameter values.** Every distinct parameter set the suite uses for these materials (77 sets: 66 neo-Hookean, 10 isotropic elastic, 1 HGO unconstrained, from 445 uses at suite commit `986005f`) passes the range checks and agrees with the FEBio closed forms for stress and tangent. The suite has no Lee-Sacks problem. The values are stored in `tests/data/febio_suite_materials.json`; the input files are not copied.

**Architecture:**

- A mixture of neo-Hookean and two independent fibers equals the sum of its parts to 1e-13 and passes the same checks as a single model. Mixtures nest and compile in FP32.
- All four volumetric functions have consistent derivatives, zero energy and pressure at J = 1, and stiffness k there.
- Parameter ranges follow FEBio's validators and carry into mixtures under prefixed names.
- Failed points (J <= 0, overflow) are flagged and zeroed, and do not disturb good points in the same launch.
- Two models that share a name do not share a compiled kernel.
- **From an element's point of view.** A single eight-node hexahedron in an updated Lagrangian form, written in NumPy for the test, takes Cauchy stress and the 6x6 tangent from the material layer. Its stiffness (material plus initial-stress terms) equals the finite-difference derivative of its internal force to 1e-7 and is symmetric, for all four models and for a mixture of neo-Hookean and HGO. A rigid motion produces no force. This checks the 6x6 index order and shear convention where an element would use them.
- HGO: fibers carry no compression; the two families are symmetric in the angle; the model is isotropic at kappa = 1/3; its energy and the derivative with respect to k2 are finite at k2 = 0, where FEBio's energy expression divides by zero.

**Chordae spring, truss law and uncoupled HGO** (added November 25):

- **Spring.** `nonlinear spring` with a linear point function, the three deformation measures, and constant or extrapolated extension. The number of points, the measure and the extension are fixed when the kernel is built; the scale and the point coordinates are float parameters. The eight chord groups of the mitral input (100 springs) therefore share one kernel, and the slack length is differentiable. Force and 3x3 stiffness match a transcription of `FENonlinearSpringMaterial` to 1e-13; the stiffness equals the finite-difference derivative of the force; tape gradients with respect to the scale and the points match finite differences.
- **Spring against FEBio runs.** The chord case of the verification draft (elongation and force logged by FEBio through slack and tension) agrees to round-off. Five further one-off runs, covering the three measures, both extensions and a five-point curve, also agreed to round-off; those are not stored.
- **A difference from FEBio in the spring tangent.** FEBio differentiates the point curve numerically (`PointCurve::derive`), which is accurate to about 1e-7 away from a knot and returns the mean slope at one. Here the slope of the active segment is exact.
- **Linear truss.** The law (Kirchhoff stress E ln(lambda)) and the force and stiffness of `FELinearTrussDomain` for one element. The stiffness equals the finite-difference derivative of the force. FEBio's converged displacements for three one-element problems satisfy this force law to 1e-12 (one-off runs, not stored). The truss element is built since ([trusses_and_springs.md](trusses_and_springs.md)).
- **Uncoupled HGO.** The deviatoric energy, stress and tangent of `FEHolzapfelGasserOgden`. It passes the same consistency and gradient checks as the coupled models. Against FEBio runs, with the volumetric terms added as `FEUncoupledMaterial` does: three stored cases with the suite's `ma34` constants, and a one-off run with the TPVR vessel constants, `pressure_model` set to `default` and rotated axes (stress and tangent 2e-12, energy 8e-13). In that run, using the global axes would change the stress by 7 percent and using the material's class-default pressure model by 9 percent, so both must come from the input.
- **A property of uncoupled HGO.** Under a pure volume change the deviatoric deformation is a rotation, so both fiber strains are exactly zero, which is where the fibers switch on. The stress is continuous there and the tangent is not. FEBio takes the active branch at zero strain and so does this code; the finite-difference check leaves those states out.

**Defects found by these tests and fixed:**

- Reverse-mode gradients through a history were wrong when the new state was made by copying the committed vector and overwriting one component. Forward values were correct. This is our error, not Warp's: Warp's differentiability guide says a vector component may be assigned only once, and the adjoint of the overwritten value is not cleared. No warning is raised, so it is easy to write. Building the state with a constructor fixed it, a test covers it, and `examples/material_interface/warp_component_write_gradient.py` shows it in a few lines.
- The gradient check itself failed for the suite's smallest moduli (1e-12) because its step was absolute. It is now relative.
- The step load curve was evaluated the wrong way round. FEBio's STEP rule returns the value of the first point whose time is greater than t, so between two points the later value already applies; this code held the earlier value until the next point. A FEBio 4.13 run confirmed FEBio's rule (a STEP curve through (0.25, 1), (0.5, 0.6), (0.75, 0.3) gave 1 at t = 0.25, 0.6 at t = 0.375 and 0.3 at t = 0.5). For the published TPVR frame the difference is whether the modulus drops just after t = 0.998 or at t = 1. Corrected, with those values in the tests.

**Things the tests corrected in this document:** an earlier statement that HGO is nearly isotropic at the published kappa = 0.33 was too strong. Changing the material axes changes the stress by up to 4.5 percent there, against about 90 percent at kappa = 0.1.

**Kernel build cost of composition** (CPU, first call, includes compilation): 1.6 s for a mixture of two components, 3.1 s for eight. Later calls reuse the kernel. Across processes, loading the ten kernels for the four models and one mixture took 12.8 s the first time on two CPU cores and 0.03 s afterwards, from Warp's kernel cache.

**Single precision.** FP32 stress error against FP64 grows as strain shrinks: 2e-4 at a strain of 1e-3, 1e-2 at 1e-5. Taking the displacement gradient as input and forming b - I and J - 1 without cancellation removes this when rotations are small (error 1e-7 at every strain tested). With a 30 degree rotation it helps by only a factor of three, because the small strain is still the difference of order-one numbers. Consequence: FP32 is adequate for soft tissue at finite strain, and is not adequate for stiff parts at small strain with large rotation, such as a nitinol frame meshed with solids. Those need FP64, or beam elements whose strain is formed in a co-rotated frame.

Apart from the single test element above, these are material-point checks. No solve is involved.

### Per-element material axes

Added November 30, 2026. FEBio reads `<ElementData type="mat_axis" elem_set="...">` in `FEBioMeshDataSection4::ParseMaterialAxes` (format 3.0 has the same rule). Each row `<e lid="i">` gives vectors `a` and `d`, and the frame is the constructor `mat3d(a, d)`: e1 = a, e3 = a x d, e2 = e3 x e1, each normalized. FEBio then takes one of two paths.

| The part's material | FEBio | Here |
| --- | --- | --- |
| Has the property `mat_axis` (`Holzapfel-Gasser-Ogden` and `HGO unconstrained` do) | The frames become a map over the elements of the part, and that map is set as the material's `mat_axis`. It replaces a `<mat_axis>` the material gave | `element_axes` (`materials/febio.py`) builds the (E, 3, 3) frames, and the domain's geometry array gets one row per element in place of one repeated row. The kernels do not change: they already read `geom[e]` |
| Has no such property (the isotropic materials) | The frame is written to the integration points, where no material reads it | Reported as having no effect |

What is read: one record per part, named by the part, with a row for every element. Refused, each by name in the coverage report: a record with rows missing (FEBio leaves the frame of such an element at zero); the `generator` form and `format="mat_points"`; an element set that is not a part; vectors that give no frame (`a` zero or parallel to `d`; FEBio has no replacement for `d` here, unlike `<mat_axis type="vector">` on a material); and a solid mixture, whose own axes compose with those of its solids (open item 6 of [integration.md](integration.md)).

The uncoupled `Holzapfel-Gasser-Ogden` takes the first path too, so the frames reach it by the same call once it runs on the three-field solid.

On shells (read at `e4df3f8`, December 4, 2026): the record is read the same way for a shell part, and FEBio uses each frame as it is at every integration point of both faces. Neither `FEElasticShellDomain` nor `FESSIShellDomain` turns it into the plane of the shell, and `FEMaterial::GetLocalCS` composes it only with a parent material's axes. Checked on tri3: `sm_patch_hgo_unconstrained` (18 tri3 of `HGO unconstrained`, a frame per element tipped out of the sheet, under pressure) matches FEBio 4.13.0 to 6e-11 of the largest value; the same run without the frames is off by 79 percent of the largest displacement, and a test holds that it is far off (`tests/test_shell_materials.py`).

Measured against FEBio 4.13.0 (`e4df3f8`), on CPU and on a Tesla P100 (`tests/test_element_axes.py`): `bk_hgo_element_axes`, eight hex8 of `HGO unconstrained` with eight frames, held at one face and pulled 5 percent at the other, the remaining nodes free. Displacement and reaction force agree to 1e-12 of the largest value and stress to 4e-12, in FEBio's 34 iterations. The input's material also has global axes of its own; run with those instead of the element data, the same input is 17 percent away in displacement, so the comparison holds the frames and FEBio's rule that the element data replaces the material's. The frames are geometry and not parameters: gradients in the material parameters pass the check with the frames in place, and no gradient with respect to a frame is exposed.

### The pressure model and local axes from the input (Handoff AD1, AD2)

Added December 5, 2026, for the TPVR inputs of model repository project 152, whose vessel is uncoupled `Holzapfel-Gasser-Ogden` with `pressure_model` "default" and `<mat_axis type="local">` 0,0,0. Read at `e4df3f8`.

| | FEBio | Here |
| --- | --- | --- |
| `pressure_model` | An enum parameter of `FEUncoupledMaterial` (`FEBioMech/FEUncoupledMaterial.cpp`): "default", "NIKE3D", "Abaqus", "Abaqus (GOH)", or the index 0 to 3 (`FEBioImport::parseEnumParam`). The constructor sets 0; `FEHolzapfelGasserOgden`'s sets 3. The input replaces it | Read for every uncoupled model, the uncoupled solid mixture and the uncoupled prestrain wrapper (`_with_pressure_model`, `materials/febio.py`). The option selects code (`volumetric.py`), so a model with a value other than its built one is a copy with the value in its name (`__pressure_model_<index>`): the domains keep kernels by the model's name. Any other value is refused |
| `<mat_axis type="local">` | `FEMat3dLocalElementMap` (`FECore/FEMat3dValuator.cpp`), parameter `local`, three node numbers of the element from 1. Init: all three zero or less gives 1, 2, 4; the third zero or less takes the second. At a point: a = x(n2) - x(n1), normalized; d = x(n3) - x(n1), or (0, 1, 0) when n3 is n2 (then (1, 0, 0) if \|d . a\| > 0.999); c = a x d, b = c x a; the columns a, b, c, normalized, reference positions | One frame per element for each part the material is on (`local_element_axes`, filled by `element_maps`), into the per-element geometry the domain already takes. Refused: a node number past the element's nodes, nodes on one line, and the type on a solid inside a mixture or wrapper (FEBio would compose it with the parent's frame) |
| A part with `<ElementData type="mat_axis">` as well | The record's map is set as the material's `mat_axis` and replaces it (`ParseMaterialAxes`) | The same; the report's row of the local axes says "no effect here, replaced by the part's ElementData mat_axis record", as on all three project 152 inputs |
| The material on a second part that has no such record | The record's map is the material's axes on every part, and it has no values on the second part's elements, so their axes are undefined | Refused on that part, naming the part with the record. Not in project 152, where both parts have records |

Measured against FEBio 4.13.0 (`e4df3f8`, MKL 2024.2 Pardiso, one thread; the skyline build gives the same iterations and logs within 1.3e-13), on CPU and on a Tesla P100, cases of `generate_tpvr_readers.py`: one hex8 of the vessel's material pulled 30 percent with free sides, with "default" (`bk_hgo_vessel_pressure_default`) and with the option left out (`bk_hgo_vessel_pressure_omitted`): displacement, reaction force, stress and J at every state within 5e-12 of the largest value, FEBio's iterations in every time step; J at the end is 1.1783 and 1.1617, so the two models are told apart (`tests/test_pressure_model.py`). A distorted 2 x 2 x 2 hex8 block of the vessel's material with kappa 0.1, local 0,0,0 and 2,7,4, and sixteen penta6 with 0,0,0: displacement, reaction force and stress within 4e-12 (`tests/test_local_axes.py`). With kappa 0.333, as in the inputs, the fibers are spread almost evenly (1/3 is isotropic) and the frame hardly matters, so the cases use 0.1. The block with a record as well equals the block with the record alone to round-off, and agrees with FEBio within 4e-12; FEBio's run with the local frames alone is 0.19 of the largest reaction away.

Iterations, held per time step and per device in `tests/test_local_axes.py`: every case takes FEBio's count in the nine time steps after the first. In the first, `bk_hgo_local_axes` takes FEBio's 5 on CPU and on a P100; `bk_hgo_local_axes_triple` FEBio's 7 on CPU and 6 on a P100; `bk_penta6_hgo_local_axes` 6 on CPU and FEBio's 5 on a P100; `bk_hgo_local_axes_record` 6 on both against FEBio's 5. So two cases differ from FEBio on CPU as well. The convergence norms differ from FEBio's from the first iteration on these blocks (iteration 1 of `bk_hgo_local_axes_triple`: residual 36.9 on CPU, 44.8 on a P100, 66.8 in FEBio), and between the CPU and GPU kernels, while the converged states agree to 1e-12.

**Why (Handoff AF5, December 6, 2026).** The cause is not the three-field solid but the switch of the HGO fibers at the reference state. FEBio adds a fiber family's stress and tangent where its strain E = kappa (I1~ - 3) + (1 - 3 kappa)(I4~ - 1) is at least zero (`FEHolzapfelGasserOgden::DevTangent`, `if (E0 >= 0)`), and this code follows it (`hgo_uncoupled.py`, `active = E >= zero`). The tangent term, 4 k1 (1 + 2 k2 E^2) exp(k2 E^2) dyad1s(dev h), does not vanish at E = 0, so the tangent jumps there. At zero displacement F = J_t J_0^-1 is the identity only up to rounding in a distorted element, so E is about 1e-16 of either sign, and the rounding of each device decides at each point. Measured on `bk_hgo_local_axes_triple` (8 hex8, 64 points, two families each), first time step, zero displacement:

- The point tangent with all fibers on has entries up to 9.8e3 (k1 = 13480); with a family off, up to 9.6e3 less. Every family is on at 21 points on the CPU and 12 on a P100; the devices take different branches at 35 points.
- The assembled K0 differs by 1.2e3 against a largest entry of 3.6e3 (34 %). The residual at zero displacement (1e-12), the element dilatation (eJ = 1) and the pressure (0) are the same on both devices.
- With the switch forced to the same branch at E near zero (a local experiment, not kept: `E >= -1e-10`, then `E >= 1e-10`), CPU and P100 give the same iterates to every printed digit, and their K0 agree to 3e-16 and their residuals at the same displacement to 4e-13. So what is assembled is otherwise the same, and the whole difference is the branch.
- FEBio's first iterate (displacement norm 4.931e-4, residual 66.8, 7 iterations) matches neither forced branch (all on: 4.995e-4, 45.4, 7 iterations; all off: 4.066e-4, 5.4e-3, 3 iterations) nor this code on either device (4.483e-4 on CPU, 4.866e-4 on a P100): FEBio's own rounding gives it a third mix of branches. Of FEBio's first-iterate quantities it is the tangent that differs; the residual and the pressure are functions of the displacement and agree once the displacements do.

A single undistorted hex8 gives F = I exactly and E = 0 on every device, so all fibers are on everywhere, which is why one hex8 agrees with FEBio to every printed digit. Matching FEBio's branch at each point would take its arithmetic bit for bit, so this is left as it is: it changes the first iterates of a time step that starts at the reference state, and at most one iteration in the cases here. The same switch is in FEBio's `HGO unconstrained` (`FEHolzapfelUnconstrained`, the same `>= 0` tests), which is why `bk_hgo_element_axes` shows it on a standard solid.

## Relation to warp.fem

Warp already ships a finite element module, `warp.fem`. Read from the installed version (1.19.0), it provides hexahedral, tetrahedral and surface meshes; Lagrange, serendipity and B-spline spaces of several degrees; quadrature; block sparse assembly with reuse of the sparsity map; projection of boundary conditions; deformed geometries; and single or double precision. Its examples include mixed nonlinear elasticity, contact between separately meshed bodies, and shape and topology optimization through the tape. It does not appear to include shell elements with thickness, beam elements, or potential-based contact.

Two findings bear on this proposal.

- **The materials work inside `warp.fem` as they are.** A FEBio-Warp model is a set of plain Warp functions, so an integrand can call it with no adapter. `tests/test_material_warp_fem.py` assembles the residual and tangent of a hexahedral grid in double precision with neo-Hookean and with HGO; the tangent matches finite differences of the residual to 1e-8 and is symmetric. `warp.fem` works with reference-configuration gradients, so these forms use first Piola stress and the tangent action, which every model carries.
- **How the tangent is formed matters more than which material is used.** Three ways to form the tangent of the same grid were compared, all in double precision and all agreeing to 1e-16. CPU, two cores, 4,096 hexahedra (32,768 integration points); timings vary by about 20 percent between runs.

| Route | HGO | Neo-Hookean |
|---|---|---|
| A. `warp.fem` form that calls the tangent action | about 650 ms | about 450 ms |
| B. `warp.fem` form on stress and 6x6 stored once per point | 210 to 260 ms | 210 to 230 ms |
| C. Dedicated hexahedron kernel, then sparse build | 55 to 70 ms | 50 to 60 ms |

Route A evaluates the material again for every trial function, which is why the one-pass form helps. Evaluating the material is 6 to 10 ms of route B. Reusing the sparsity map (`construction="mapped"`) did not change A or B on CPU. These timings have not been repeated on a GPU.

A correction: an earlier version of this section compared assembly with the material evaluation alone and reported a gap of about one hundred. That compared unlike things. A first, plain version of the dedicated kernel took about 490 ms, no faster than `warp.fem`; the figure above is after one rewrite of its inner loop.

What follows for the design:

- Keep both forms on every model. The tangent action is what a matrix-free operator consumes and the simplest thing to write in a `warp.fem` form. The one-pass stress and 6x6 tangent is what an assembled element consumes, in `warp.fem` or in a dedicated kernel, and it also serves partial assembly, where the tensors are stored at the points and applied without forming a matrix.
- `warp.fem` is a good basis for the reference tier and for checking elements: it is already written, tested by the Warp team, and differentiable.
- Whether the fast tier needs dedicated element kernels, and whether to assemble the matrix or apply it matrix-free, are element and solver questions. They are taken up in a separate draft on assembly, with the comparison script, so that this proposal stays about materials.

## Coupling to MFEM

Unchanged in substance. The exchange kernel returns Cauchy stress and the 6x6 spatial tangent in FEBio `tens4ds` order into caller-owned memory, which is what the FEBio-MFEM immersed FSI plugin's domains consume, and now uses the one-pass function when a model has one. The volumetric functions match that code's `QUAD` (FEBio `Abaqus`) and `ST91` (FEBio `NIKE3D` and `Abaqus (GOH)`) energies. The MFEM-side shim is not written.

## Decisions so far

- Updated Lagrangian with Cauchy stress as the consumed form (Jeff).
- Coupled models by default; uncoupled only for near-incompressibility and only with a multi-field element (Jeff).
- Verification against the FEBio test suite (Jeff, Steve).
- The pilot implementations are not the basis for the design (MJ, Steve).
- Superelastic nitinol for beams, kept as a shell for now; no shape-memory material in FEBio for now (MJ).
- A non-finite result is handled like a negative Jacobian. FEBio retries the step in both cases, so this needed no question.
- Chordae follow the published valve models (Wu et al. 2022; arXiv 2509.22865): tension-only two-node springs with zero force until the elongation passes a threshold and a linear response beyond it, modeled with FEBio's `nonlinear spring`. The repository's mitral input has eight such groups, with thresholds of 2 to 12 mm. This is now implemented. Trusses are now the priority for chordae: current valve models use branched networks of `linear truss` elements (Mangine, Laurence et al., arXiv 2411.09599). The linear truss law is in place, the truss domain is built since ([chordae note](trusses_and_springs.md)), and the elastic-truss route waits on question 7.

## Initial explorations

A summary of "What has been checked", in the form used across the design notes.

| Explored | Result |
| --- | --- |
| Four coupled solid models against FEBio's closed forms and source | Agree; every parameter set the FEBio test suite uses for them passes (77 sets) |
| The same models and uncoupled HGO against FEBio runs at a material point | Twelve cases agree to 1e-10 (verification draft); twenty-two with Ogden and Fung orthotropic (December 1) |
| Solid mixtures composed before compilation | Equal to the sum of their parts to 1e-13; nest; compile in both precisions |
| Gradients on the tape with respect to parameters, deformation and material axes | Match finite differences for every model |
| Single precision against double | Adequate for soft tissue at finite strain; not for stiff parts at small strain with large rotation |
| An element consuming Cauchy stress and the 6x6 tangent | Stiffness equals the derivative of the internal force to 1e-7 |
| Chordae spring and linear truss laws | Match FEBio's source formulas; one kernel serves all chord groups of the open mitral input |
| FEBio's `elastic-truss` on one element | Slow or failed convergence with full Newton (question 7) |
| A material in a run with elements and a solver | In the run path draft, through the binding |
| A GPU run | The tests pass on a GPU (November 27); timings not repeated there |

## Decision points

Each row summarizes a question below, where the full text and what was checked are given. IDs follow the scheme of the design set (T for materials).

| ID | Decision | Options | Proposed | For | Detail |
| --- | --- | --- | --- | --- | --- |
| T1 | When a material tree is composed | (a) In Python before compilation, one kernel per tree. (b) At run time, as FEBio | (a) | Steve | Question 1 |
| T2 | Geometry for fibers | (a) One named field per fiber in a flat per-point vector. (b) Something richer, for continuous fiber distributions | (a) for the first models | Steve | Question 2 |
| T3 | Integer, boolean and enumeration parameters | (a) Fixed when the kernel is built. (b) Changeable during a run | (a) | Steve | Question 3 |
| T4 | Parameter ranges for Lee-Sacks | Non-negativity for c0, c1, c2 and k was added here; FEBio declares none | Keep, if the FEBio team agrees | Steve | Question 4 |
| T5 | HGO energy at k2 = 0 | FEBio's energy divides by k2; a finite form is used here | Keep the finite form | Steve | Question 5 |
| T6 | The FEBio reference at a material point | (a) One element under prescribed deformation with logged values. (b) FEBio's material test diagnostic | (a), which is in use | Steve | Question 6 |
| T7 | A nonlinear chord material | FEBio's `elastic-truss` with a solid material, or a uniaxial law on the linear-truss structure | Depends on the answer; see decision C2 in the [chordae note](trusses_and_springs.md#7-decision-points) | Steve, Jeff | Question 7 |
| T8 | The vessel wall: uncoupled or coupled HGO | (a) Uncoupled on a three-field element, as published. (b) Coupled on standard elements | See decision E3 in the [elements note](elements.md#7-decision-points) | Jeff | Question 8 |
| T9 | What the MFEM exchange returns | Cauchy stress and the full 6x6; whether a secant form is also needed | Open | Ryan | Question 9 |
| T10 | How kernels are grouped and shipped | One module per material tree, or a named module per model; ahead-of-time compilation | Open | Warp team | Question 10 |
| T11 | Precision by domain | (a) Double everywhere. (b) Double for stiff parts, single for tissue and for contact queries | (a) for the reference tier; (b) to plan for | Warp team | Question 11 |
| T12 | `warp.fem` for nonlinear solids | Point data stored once and indexed in the integrand, or a faster route | The run path uses this route for hex8 and tet4 with `solids="warp.fem"`; by default both go to the dedicated kernels (tet4 since December 2, 2026). Still open | Warp team | Question 12 |
| T13 | Shells | Dedicated kernels here, or a shell element in `warp.fem` | See decision E2 in the [elements note](elements.md#7-decision-points) | Warp team | Question 13 |
| T14 | Tangents that Newton and the adjoint do not share | `tangent_scale` on isotropic Lee-Sacks scales the tangent only. (a) Carry both the scaled and the true tangent. (b) Drop the scaling | (a). Newton then matches FEBio and the adjoint stays exact; see decision S2 in the [sensitivity note](sensitivity.md#6-decision-points). Built as (a), described below; still open | Steve, Jeff | Integration note |

For gradients: parameters are device arrays by region, options are fixed when the kernel is built, and the tape differentiates each model as written. What is still open for gradients at this layer is T14.

**T14 as built (November 28).** The material model stays the exact tangent, which the adjoint needs. A model whose FEBio counterpart has `tangent_scale` gives one more function, `newton_tangent_correction(F, g, p, tangent_scale)`: what the setting adds to the spatial tangent for Newton. For isotropic Lee-Sacks, where `c0` enters the tangent in one term only (`FEIsotropicLeeSacks::Tangent`), that is `dyad4s(I) * 2 c0 (tangent_scale - 1) / J`. The value of the input is kept on the bound material, and the brick domain (hex8 solids and quad4 shells; penta6, tri3 shells and, since December 2, tet4 as well) adds the term to the tangent it gives Newton when `apply_tangent_scale` is set; `linearize(exact=True)` never has it. `build_system` sets the flag with the choice `material_tangent="febio"` ([deviations.md](deviations.md), table of defaults) and not otherwise. As built that was not the default; it is since December 1, 2026 (issue 70). The coverage report says when a model has the setting and it is not applied. Solids through `warp.fem` (hex8 and tet4 with `solids="warp.fem"`) do not apply it under either value, and the report has a row for such a part. Tests: `tests/test_tangent_scale.py`.

What it does to iteration counts, measured with FEBio 4.13.0 (`e4df3f8`) on the dynamic shell patch `sh_lee_sacks_pressure` (100 steps), and reproduced here step by step where FEBio converges (`tests/test_tangent_scale.py`, `tests/test_quasi_newton.py`):

| `tangent_scale` | Strategy | FEBio iterations | FEBio reformations |
| --- | --- | --- | --- |
| 1 (the input as stored) | Full Newton | 1,397 | 1,397 |
| 2 | Full Newton | 1,702 | 1,702 |
| 3, 10 | Full Newton | Does not converge within `max_refs` in the first step | |
| 1 | BFGS, `max_ups` 10 | 779 | 107 |
| 10 | BFGS, `max_ups` 10 | 3,029 | 356 |

So on this patch the setting costs iterations: it trades a slower, steadier approach for robustness that this small problem does not need. Whether it helps a hard closure is a question for the application runs.

In the [work plan](work_plan.md) per-element material axes were package W12; they are built ("Per-element material axes", above).

## Questions for reviewers

Each question was checked before being asked: against the FEBio source (develop, commit `552138d`), the FEBio test suite (commit `986005f`), the Warp 1.19.0 source and documentation, the immersed FSI plugin source, or the project papers. What we found is stated with the question. Four questions from the previous version were answered by those sources and have been removed; they are recorded under Decisions or as findings above.

**Steve**

1. Composition when the kernel is built. Tested here: mixtures nest, compile in both precisions, and cost 1.6 to 3.1 s to build once. Is this an acceptable counterpart to FEBio's run-time composition, given that each distinct material tree compiles its own kernel?
2. Geometry for fibers. FEBio's fiber materials hold their own fiber vector (`FEElasticFiberMaterial::m_fiber`), separate from `mat_axis`. Here that is one named three-component field per fiber in a flat per-point vector, tested with two independent fibers in a mixture. Is that enough for what fiber materials need, and what would continuous fiber distributions require beyond it?
3. Build-time options. FEBio's load controllers can drive integer and boolean parameters as well as real ones (`FEModel.cpp`). In the test suite, the material parameters under a load curve are all real-valued (seven names, 29 uses). Is it safe to fix integer, boolean and enumeration parameters when the kernel is built, or is there a case where one changes during a run?
4. Lee-Sacks ranges. `FEIsotropicLeeSacks` and its uncoupled form declare no parameter ranges. We added non-negativity for c0, c1, c2 and k. Is that right? The suite has no Lee-Sacks problem; would one be welcome there?
5. HGO at k2 = 0. In `FEHolzapfelUnconstrained.cpp` the range for k2 allows zero, and the strain energy divides by k2 (stress and tangent do not). Is that worth changing in FEBio? Here the energy uses a form that is finite at k2 = 0.
6. A FEBio reference at a material point. The verification draft (pull request 4) now uses one element under `FEBCPrescribedDeformation` with FEBio's element log variables for the deformation gradient, stress and tangent, which average over the element's integration points; with a uniform deformation those are point values, and the models here agree with them (see What has been checked). FEBio also has a material test diagnostic (`FEBioTest/FEMaterialTest`, uni-axial and simple shear scenarios), which we have not used. Is the prescribed-deformation route the one you would recommend, and is the diagnostic maintained?
7. Trusses for chordae. FEBio has two truss domains. `linear-truss` uses the `linear truss` material (Kirchhoff stress E ln(lambda)) with the scalar stiffness V/l^2 (E - 2 tau). `elastic-truss` evaluates any solid material at F = diag(lambda, lambda^-v, lambda^-v), which is what a hyperelastic chord would need; in `FEElasticTrussDomain::ElementStiffness` the scalar stiffness is `k = E`, with the linear-truss expression commented out. In a one-element test here (neo-Hookean, E = 1000, v = 0.3, about 5 percent stretch, FEBio 4.13 built from source without MKL), with full Newton (`max_ups` 0) the elastic-truss domain took 172 iterations at a cross-sectional area of 1 and did not converge at an area of 0.001, where the linear-truss domain took 30 in both. With the default BFGS settings and tolerances both domains took about 30, and the elastic-truss displacements at the two areas differed in the fourth digit, where they should be equal. The test suite uses `linear-truss` in three problems and `elastic-truss` in none. Is the elastic-truss domain still in progress, and is it what you would recommend for chordae with a hyperelastic material? If so, what should its tangent be?

**Jeff**

8. The published outflow tract model (Zelonis et al., Table 1, and the six open input files) uses uncoupled HGO with c = 200 kPa and k = 1500 kPa, a bulk to shear ratio of 7.5, well under the ratio of about 100 you gave as the threshold. Should that case be run as coupled going forward? Both forms are now implemented at the material level and agree with FEBio runs; the uncoupled one needs a three-field element before it can run.

**Ryan**

9. The plugin's immersed elastic domain calls `Stress` and `SolidTangent`, takes the tangent as a `tens4dmm`, and has switches for secant stress and secant tangent. The exchange kernel here returns Cauchy stress and a full 6x6 in the same pair order (11, 22, 33, 12, 23, 13), stored by rows where `tens4dmm` stores by columns. Is the secant form needed from the Warp side, and is there anything else the domain reads from the material point?

**Warp team**

10. Kernels per material tree. The code generation guide describes building kernels from captured functions, which is what is done here, with one `module="unique"` kernel per material tree. Measured cost is under Kernel build cost above. For a library of this shape, would you keep one module per tree, or group a model's kernels in a named module, and is ahead-of-time compilation the intended route for deployment?
11. Precision. Single precision loses the stress at small strain (table above), so stiff parts need FP64 while tissue does not. In 1.19.0, `wp.Mesh` and `wp.Bvh` accept only `vec3` (FP32) points and bounds, while `wp.HashGrid` accepts FP64. For contact between FP64 bodies, is casting positions to FP32 for the queries the intended pattern, and is mixed precision by domain reasonable to plan for?
12. `warp.fem` for nonlinear solids. With the material evaluated once per point and stored, `fem.integrate` assembled the tangent in 210 to 260 ms on CPU against 55 to 70 ms for a dedicated hexahedron kernel (table above); no GPU numbers yet. Is storing point data and indexing it by `s.qp_index` the intended way to avoid re-evaluating a material per trial function, and is there a faster route within `warp.fem` that we missed?
13. Shells in `warp.fem`. The valve models use four-node quadrilateral shells with thickness (0.396 mm), and FEBio's elastic shell domain carries a second displacement per node for the back face (`sx`, `sy`, `sz`) with integration through the thickness. `warp.fem` 1.19.0 has surface meshes embedded in 3D (`Quadmesh3D`, `Trimesh3D`) but no shell abstraction that we could find: no thickness, director or through-thickness rule. In a short check outside this PR, a `Quadmesh3D` with two `vec3d` fields, the surface gradient, the surface normal and a hand-written two-point rule through the thickness compiled and integrated in FP64. Is that the route you would take for shells, with the shell kinematics written in the integrand, or is a shell element type planned or better placed in `warp.fem` itself? Is there shell work elsewhere (Newton, for example) that we should build on instead?

## Next steps

1. Verification harness: in place for material points, elements and small problems ([verification.md](verification.md)).
2. Assembly: decided, full assembly ([assembly.md](assembly.md)).
3. A three-field element, so the uncoupled HGO can run (element work). Built November 30, 2026, in the penalty form.
4. A truss domain on the `linear truss` law and a discrete spring domain: built ([trusses and springs note](trusses_and_springs.md)). A nonlinear chord material waits on question 7.
5. `tangent_scale` as a Newton tangent: built (T14 as built, above). Per-element material axes: built ("Per-element material axes", above).
6. The timings on a GPU. The tests have been run there (November 27).
6. Later, as dedicated work: the superelastic law.
