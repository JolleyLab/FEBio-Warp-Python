# Verification against FEBio: design note

**Draft for discussion, v2.2, November 24, 2026.** Revised after review by Steve Maas on pull request #4. It was tabled until FEBio-Warp could read and run a FEBio input file, which it now can. **Status, November 27, 2026:** merged to `main` (pull request 4), with the reader (pull request 5) and the run path template (pull request 6), so FEBio-Warp now reads FEBio inputs and runs small ones; the harness of step 3 was then the next piece to build (see the status of November 28 below for what exists of it). It was posted to agree the shape of the harness and to keep the inputs and references assembled so far in one place while input and output is worked on.

**Status, December 3, 2026: a second FEBio build for the contact potential.** FEBio develop at commit `a2a2bdac` (December 3, 2026), which integrates the contact potential (`95d1998a`) and the edge-to-surface contact potential (`a2a2bdac`) over the reference configuration, is built beside 4.13.0 (MKL Pardiso). Its references for the nine small contact inputs are in `references/small_problems/febio_dev/` (`make_references.py --out febio_dev`; each names its build), beside those of 4.13.0 in `febio/`, which are unchanged. `contact="febio-dev"`, the default since then, is compared with them and with that build's run of suite `co62` (`tests/test_contact_febio_dev.py`; [contact_in_run.md](contact_in_run.md), "What changed from v0.10"); everything compared with a 4.13.0 reference asks for `contact="febio-4.13"` by name. FEBio develop does not complete `co62` (it stops at time 0.9, as this code does with that law), so the suite's stored counts for it stay those of 4.13.0.

**Status, November 28, 2026.** FEBio 4.13.0 at `e4df3f8` is now also built on the GPU workstation (`tools/build_febio.sh`, with `FEBIO_STATIC_STDLIBS=OFF` there), so references can be made, and iteration counts compared, on the machine that runs the GPU tests. New since the status above: a static shell patch on four chord springs against FEBio's plot file; the two stored dynamic cases, with FEBio's iteration counts reproduced; suite problems `bt01`, `di01`, `di02`, `dy16` and `dy07` against the suite's stored step count, iteration count and solution norm; two stored contact cases in a run. Where a comparison is to FEBio's convergence tolerance and not to round-off, the test and the note say which and why. A survey of the FEBio test suite at `986005f`: the coverage report accepts 23 of its 549 inputs. In `tests/test_febio_suite.py`, six reproduce the suite's stored step count, iteration count and solution norm exactly (`co62`, the contact potential problem, among them: 20 steps and 85 iterations; two of the six only with FEBio's line search), and ten more, which FEBio ran with BFGS, agree on the solution norm (two of them run only with the line search). Five are compared in the element and dynamics tests (`bt01`, `di01`, `di02`, `dy07`, `dy16`). For the last two the solution at the end is zero, so that the stored norm is only what FEBio's iteration leaves at its tolerance (`sh52`, `mi16`). The closure of the open mitral input is compared with FEBio's stored results as an example ([contact_in_run.md](contact_in_run.md)). Beside these, each section has small closed-form tests that need no FEBio result: the consistent mass, a free body under the time integration scheme, the decay under mass damping, the linear solve on small matrices.

**Status, December 3, 2026.** The counts in this note are those of the dates they carry. Today: `references/small_problems` holds 164 small inputs with FEBio references ([its README](../../references/small_problems/README.md) lists what each is compared in); on December 2 the coverage report accepted 70 of the suite's solid-module inputs and 60 were compared with the suite's stored values (`tests/test_febio_suite.py`, whose header has the list); and one open application input with truss chordae, `Parametric_Mitral.feb` of project 153, is compared with a FEBio run ([references/model_repository](../../references/model_repository/README.md), `tests/test_model_repository.py`). A general runner that compares fields with the plot file of a pinned FEBio build is still not built.

**Layout.** This note follows the layout of the design set: a flow diagram, what has been explored, and decision points with options and a proposal ("Initial explorations" and "Decision points" below). The [design overview](overview.md) shows where it sits, [remaining areas](remaining_areas.md) lists every decision by reviewer, and the [work plan](work_plan.md) says what depends on it.

## Goal

Make it easy to validate FEBio-Warp against FEBio.

## The harness

1. Take a FEBio input file.
2. Run it once in a pinned FEBio build and store the results as the reference.
3. Run the same input file in FEBio-Warp.
4. Compare the two at a stated tolerance and report pass, known difference, or not yet runnable.

It does not check FEBio against anything. The first draft did (FEBio against closed forms and against the test suite's stored values), and that has been removed. What was built along the way and serves steps 1 and 2 is kept below.

## At a glance

The harness, and what each comparison level needs from FEBio-Warp.

```mermaid
flowchart TB
    input([".feb input<br/>suite problem, small input, or open application model"])
    input --> febio["Pinned FEBio build<br/>run once"]
    febio --> ref[("Stored reference<br/>logged data, FEBio version, build, input hash")]
    input --> fw["FEBio-Warp<br/>reads and runs the same file"]
    ref --> cmp{"Compare at a stated tolerance"}
    fw --> cmp
    cmp --> pass["Pass"]
    cmp --> known["Known difference"]
    cmp --> notyet["Not yet runnable"]
```

```mermaid
flowchart LR
    mp["<b>Material point</b><br/>stress and tangent<br/>needs: a material model"] --> el["<b>Element</b><br/>nodal forces on a patch<br/>adds: reader, element"]
    el --> sp["<b>Suite problem</b><br/>displacements, stresses, reactions, contact<br/>adds: loads, contact, solver"]
    sp --> app["<b>Application</b><br/>open valve and device models<br/>needs everything"]
```

## What has to come first

Step 3 needs FEBio-Warp to read and run a FEBio input file. When this note was written it could not. Since the merge to `main` the reader and central model (pull request 5, written in this repository and not on pyfebio) read every suite input, and the run path template (pull request 6) runs single-element and small-mesh inputs with pressure, two materials and the automatic time stepper. The harness builds on these.

Comparisons become possible in this order, each needing more of FEBio-Warp than the one before:

| Comparison | Needs from FEBio-Warp | State |
|---|---|---|
| Material point: stress and tangent for a given deformation | A material model | Working (below) |
| Element: nodal forces for a patch with every node prescribed | Reader, material, element | Single elements and small meshes compared through the run path |
| Suite problem: displacements, stresses, reactions, contact | Reader, elements, loads, contact, solver | 31 suite problems against the suite's stored values on November 29 (23 on November 28; `tests/test_febio_suite.py`, `tests/test_steps.py` and the element and dynamics tests); fields against FEBio's plot file for suite `co62` and the small output cases (`tests/test_valve_outputs.py`); no general runner yet, and the suite stores no plot file |
| Application: the open valve and device models | Everything | The closure of the open mitral input, as an example (`examples/valve/mitral_closure.py`); the open clip input is read by the coverage report ([valve_workflow.md](valve_workflow.md), section 7), with no run, example or comparison kept here; the device inputs do not run |

## What can be compared today

`tests/test_febio_agreement_material_point.py` takes the material and the deformation from a FEBio input file, evaluates the FEBio-Warp material model of that FEBio type, and compares Cauchy stress and spatial tangent with the stored FEBio reference for that same file. The inputs are single elements under FEBio's `prescribed deformation` boundary condition, so the deformation is uniform and FEBio's logged element values are point values.

Since December 1, 2026 there are twenty-two cases, the ten new ones for `Ogden` and `Ogden unconstrained` (uniaxial, biaxial with two equal stretches, general) and `Fung orthotropic` and `Fung-ortho-compressible` (biaxial and general, with material axes away from the global frame); all agree to 1e-10, at the material point and through the run path (`tests/test_prescribed_deformation.py`). With the models in the materials draft (#2), all twelve material-point cases of that draft agree to 1e-10: Lee-Sacks under four deformations, HGO unconstrained under three and HGO uncoupled under three (one of each with material axes away from the global frame), isotropic elastic under one, and neo-Hookean under one. The measured differences are about 1e-12, the limit of FEBio's log output. The test reads the material axes from the input's `mat_axis` vectors, and for an uncoupled material it adds the volumetric terms as `FEUncoupledMaterial` does before comparing. The chord case is compared in the same file: the FEBio-Warp spring, evaluated at the elongations FEBio logged, reproduces FEBio's logged force through slack and tension. The test is skipped only where the material layer is absent.

## Step 1: inputs assembled so far

**The FEBio test suite** (https://github.com/febiosoftware/TestSuite, commit `986005f`), 549 input files. `references/febio_suite/survey.py` lists the materials, elements, contact types and loads each one needs, so that at any time we can say which suite inputs FEBio-Warp should be able to run. By material alone, as surveyed on November 24, 2026 (the scoreboard below is the current count of what runs): 156 use only materials FEBio-Warp has, 194 need a missing material, 35 are rigid only, and 164 are fluid, mixture or FSI and set aside.

**The suite scoreboard.** `tools/suite_scoreboard.py` runs the coverage report of the run path (`inspect_model`) over every solid-module input of the suite, runs the runnable ones with FEBio's value in every area, and compares steps, iterations and the solution norm with the values the suite stores. It prints the totals, the missing features by the number of inputs each is the sole blocker of, and one row per runnable input; `--json` and `--compare` list what a change moved. It replaces `tools/survey_inputs.py`, which called the older coverage report. As observed on November 29, 2026, with the constant body force, FEBio's quasi-Newton strategies and several analysis steps built (Quadro RTX 8000 for the GPU column), with the norm compared at 1e-4; the column `main` is `572e3bf`, before those, where CPU and `cuda:0` gave the same totals:

| | `main` | CPU | `cuda:0` |
| --- | --- | --- | --- |
| Solid-module inputs | 374 | 374 | 374 |
| Runnable | 27 | 37 | 37 |
| Steps and iterations equal FEBio's in this run, and the norm agrees (`counts`) | 10 | 29 | 28 or 29 |
| The norm agrees on another path (`norm`) | 11 | 3 | 4 or 3 |
| The norm differs (`sh52`, and on `main` also `mi16`: the solution at the end is zero) | 2 | 1 | 1 |
| No stored values (`oi06`, `oi08`, `oi10`, `oi11`) | 4 | 4 | 4 |

The ten inputs that became runnable are `dy01`, `dy02`, `dy17`, `sh10`, `sh32` and `sh34` (the constant body force) and `ms01`, `ms02`, `ms03` and `ms05` (several steps). The `norm` row on CPU is `di03` and `mi31`, whose BFGS paths depend on round-off in FEBio as here (`tests/test_febio_suite.py` has the measurements), and `sh58` (105 dynamic steps with the line search at its threshold: 434 iterations on CPU where FEBio took 435). On `cuda:0` the count of `sh58` varies from run to run (430 to 437 over 20 runs on `main`; [linear_solve.md](linear_solve.md) has ten more), so it was in the `counts` row in one of two runs there and in the `norm` row in the other, and `sh05` joined the `norm` row in both with 126 iterations against FEBio's 125. A count is a sum of decisions at thresholds, so `counts` means equal as observed in that run, not a promise; the test gives `sh58` an allowance of 2 on CPU and 24 on CUDA. Over 400 runs on CUDA on December 1, 2026, the count was 429 to 447 and the norm up to 1.16e-4 from FEBio's (on CPU 1.5e-6), each run converged to the input's `dtol` of 1e-3; about 3 percent of the runs make up the far end of both. The test's limit on the norm of `sh58` on CUDA is 2.5e-4 for that reason, and 5e-5 on CPU ([linear_solve.md](linear_solve.md#repeatability-from-run-to-run) has the distribution and the cause). The scoreboard is a tool for the working loop; the lists in the tests, with their tolerances and reasons, stay the record of what is verified.

**December 1, 2026: four more.** With `Ogden`, `Ogden unconstrained`, `Fung orthotropic` and `Fung-ortho-compressible` ([materials.md](materials.md)), `ma01`, `ma02`, `ma12` and `ma48` are runnable (45 inputs are now: the 37 of the table, the beam problems `bt02` to `bt05` added since, and these four), each a block of 128 or 150 hex8 that FEBio ran with BFGS, the two uncoupled ones on the three-field solid. All four are in the `counts` row on CPU and on `cuda:0` (Quadro RTX 8000): FEBio's steps and iterations (12 and 101, 10 and 30, 10 and 51, 10 and 39) and its norm to 3e-13 to 6e-13. They are in `FEBIO_STRATEGY` of `tests/test_febio_suite.py`. The other eight suite inputs with these materials wait on something else: a non-constant body load (`bf01`), sliding contact against a rigid body (`co28`, `co29`, `co37` to `co40`), and a traction load with a viscoelastic material (`ma16`). The table above is as observed on November 29 and was not run again in full.

**December 2, 2026: nine more, and one fewer.** With `Mooney-Rivlin`, `Veronda-Westmann` and the other leaflet and patch materials ([materials.md](materials.md)), 54 inputs are runnable. Seven are compared, all `Mooney-Rivlin` on the three-field solid and all in the `counts` row on CPU: `mi03`, `mi09`, `mi26`, `mi27`, `mi30`, `tu01` and `tu02` take FEBio's steps and iterations (50 and 125, 12 and 65, 10 and 40, 10 and 30, 25 and 228, 10 and 29, 10 and 80) and its norm to 3e-12 or better; they are in `FEBIO_STRATEGY`. Two more, `oi01` and `oi03` (`Veronda-Westmann` with a rigid body), are tests of FEBio's output with no stored norm; they run (10 steps, 28 iterations each, about 140 s on CPU) and are not compared. `mi35` (`Veronda-Westmann`) sets `logSolve`, a transformation of the residual in `FESolidSolver2` that lets FEBio take the load in two steps; that setting was passed over by the coverage report and is now reported as not supported, so `mi35` is not runnable. The other suite inputs with these materials wait on something else: damage or viscoelastic wrappers around the fibers (`dm01` to `dm16`, `ma71`, `ma72`), `continuous fiber distribution` (`cf01` to `cf08`, `sh36` to `sh39`), an uncoupled material in a dynamic analysis or on tet4 (`dy12`, `dy15`, `te01`), sliding contact, rigid bodies that respond to load, and the fluid and biphasic modules.

**December 2, 2026, second part: six more.** With the two transversely isotropic Mooney-Rivlin materials, a fiber per element and the `in-situ stretch` generator, 60 inputs are runnable. Five are compared and are in the `counts` row on CPU: `fi02`, `fi04` and `fi08` (`trans iso Mooney-Rivlin` on the three-field solid; 10 steps and 55, 30 and 30 iterations) and `ps01` and `ps03` (prestrain around `coupled trans-iso Mooney-Rivlin`; one step and 5 and 4 iterations), each with FEBio's norm to 2e-12 or better. `oi04` runs and has no stored norm. `ps02` and `ps04`, which add the `in-situ stretch` and `prestrain` constraints ([prestrain_constraints.md](prestrain_constraints.md)), followed the same day: one step and FEBio's 15 iterations each, the norm to 2e-12 and (for `ps04`, which ends where it started, with a norm of 1.6e-7) to 6e-10. That makes 62 runnable and 52 compared. The other inputs with these materials on active contraction (`fi01`), other fiber generators (`fi06`, `fi10`, `mi53`), viscoelasticity (`ma07`) and uncoupled materials on shells (`sh40`, `sh41`).

**December 2, 2026, third part: two more.** With history at the integration points and FEBio's `viscoelastic` material ([materials.md](materials.md), "History at the integration points"), `ma05` and `ma06` are runnable and compared, both in the `counts` row on CPU: FEBio's steps and iterations (25 and 30, with the time steps of FEBio's time stepper; 14 and 19) and its norm to 5e-14 and 5e-12. The third suite input with the material, `bp18`, is of the biphasic module.

**December 2, 2026: `co26`.** With `tied-node-on-facet` ([contact.md](contact.md#tied-contact-node-on-facet-penalty-form)), `co26`, the suite's one input with that interface, is runnable (55 inputs are). It is in the `counts` row on CPU and on a Tesla P100: FEBio's 10 steps and 30 iterations and its norm to 2.6e-13. It was in `FEBIO_STRATEGY` until December 3, 2026; it is compared in `tests/test_tied.py`, in the quick tier.

**December 2, 2026: `co07`, `co41` and `sh28`.** With `sliding-elastic` between two deformable bodies ([contact.md](contact.md#sliding-elastic-between-two-deformable-bodies)), `co07`, `co41` and `sh28` (shells against a rigid body that the input moves) are runnable. All three are in the `counts` row on CPU and on a Tesla P100: FEBio's steps and iterations (40 and 182, 10 and 46, 10 and 32) and its norm to 3e-13, 2e-12 and 3e-13. They are compared in `tests/test_sliding_pair.py` (`co41` in the quick tier, `co07` and `sh28` in `all`); until December 3, 2026 they were also in `FEBIO_STRATEGY`. `co07` takes the stored 182 iterations only with the stiffness of the interface stored as FEBio's symmetric format stores it; `co51`, the same interface on shells, waits on shell bottoms. With friction ([contact.md](contact.md#friction)) `co47` is runnable too and in the `counts` row on both: 51 steps and 292 iterations, FEBio's count in every step, and the norm to 2e-12; it is compared in `tests/test_sliding_pair.py`, in the comprehensive tier. So is `co34`, which sets `knmult` 1 without friction (20 steps, 42 iterations, the norm to 1e-12).

How far the suite covers what the valve and device models use (problems in scope):

| Feature | Used by | Suite problems | Examples |
|---|---|---|---|
| Hexahedral (hex8) solids | Device (vessel) | 295 | most of the suite |
| Neo-Hookean | Device (crimping tubes) | 220 | most of the suite |
| Quadrilateral (quad4) shells | Valve | 51 | `sh` series |
| Dynamic analysis | Valve, device | 44 | `dy` series |
| Pressure load | Valve | 24 | `ma06`, `ma11` |
| Load curve on a material parameter | Device (frame modulus) | 13 | `ma20` to `ma25` |
| Isotropic elastic | Device (frame) | 12 | `dy10`, `mi02` |
| Tetrahedral (tet4) solids | Device (frame) | 10 | `ar05`, `ar09` |
| Sticky contact | Valve (dilation model) | 3 | `co42`, `sh30`, `sh31` |
| Triangular (tri3) shells | Device (crimping tubes) | 3 | |
| Nonlinear spring | Valve (chordae) | 2 | `di04`, `oi05` |
| Local material axis | Device (vessel fibers) | 2 | |
| Uncoupled Holzapfel-Gasser-Ogden | Device (vessel) | 1 | `ma34` |
| Ogden (uncoupled) | Patches and vessels (silicone, soft tissue) | 6 | `ma01`, `bf01` |
| Ogden unconstrained | The same | 4 | `ma02` |
| Fung orthotropic (uncoupled) | Orthotropic patch tissue | 1 | `ma12` |
| Fung-ortho-compressible | The same | 1 | `ma48` |
| Contact potential | Valve, device | 1 | `co62` |
| Mass damping | Valve, device | 1 | `dy17` (trusses) |
| `normal displacement` boundary condition | Device (crimping tubes) | 1 | `ma49`; `bk_normal_displacement_tube` added |
| Wedge (penta6) solids | Device (vessel) | 1 | |
| Isotropic Lee-Sacks | Valve | 0 | none |

The general machinery is well covered. The features most specific to these models are thin.

**Small inputs where the suite is thin,** in `references/small_problems/inputs/`. Twenty-two FEBio 4.0 input files when this was written and 37 on November 29, each mirroring or extending a suite problem or a setting of an open model, all generated geometry.

| Inputs | Feature | Mirrors or extends |
|---|---|---|
| `mp_lee_sacks_*` (4) | Isotropic Lee-Sacks | Leaflet parameters of the open mitral model |
| `mp_hgo_*` (6) | HGO, uncoupled and unconstrained; two with material axes away from the global frame | Parameters of `ma34` |
| `mp_isotropic_elastic_general` | Isotropic elastic | Device frame constants of the open TPVR inputs |
| `mp_neo_hookean_general` | Neo-Hookean, as a control | Parameters of `co62` |
| `ch_chord_slack_tension` | Nonlinear spring through slack and tension | `di04`; chord of the open mitral model |
| `ch_truss_chords`, `ch_spring_chords` | A block held by four chords from one fixed point, as trusses and as springs of FEBio's three spring types (added November 27 with the chordae draft) | `bt01`, `di01`; chord networks of the valve models |
| `bk_contact_potential_patch` | Contact potential, non-matching meshes | `co62` |
| `sh_self_contact_fold` | Contact potential self-contact of one shell surface | The open mitral model's leaflet contact |
| `sh_lee_sacks_pressure` | Lee-Sacks shells under pressure, with mass damping | The open mitral model's settings |
| `bk_mass_damping` | Mass damping on a solid | `dy17` |
| `bk_modulus_load_curve` | A modulus on a load curve | `ma20` to `ma25` |
| `bk_ring_in_tube` | Crimp under contact potential, then a modulus step | The open device model's mechanism |
| `bk_hgo_three_field` | Three-field HGO on a 2x2x2 block | `ma34` |
| `bk_body_force`, `bk_element_set_loads`, `bk_mass_damping_ramped`, `bk_contact_potential_ramped_kc`, `lc_extend_modes` (added November 28) | A constant body force; body loads on an element set; load curves on `C` and on `kc`; the extend modes of a load curve | `dy01`, `dy17`; [dynamics.md](dynamics.md) |
| `sh_two_step_pressure`, `bk_two_step_fix`, `bk_two_step_contact` (added November 29) | Loads, conditions and an interface that act in one analysis step | `ms01` to `ms05`; [steps.md](steps.md) |
| `sh_annulus_map`, `sl_fixed_curve`, `sl_moving_curve`, `sl_smooth_step`, `se_patch_to_target`, `se_patch_to_target_flipped`, `se_patch_to_quad_target` (added November 28) | A prescribed value per node from a map; the `slide-line` constraint; `sliding-elastic` with tension against a fixed rigid target | The public FINESSE inputs; [shape_enforcement.md](shape_enforcement.md) |

**The open application models** in the FEBio model repository (https://repo.febio.org/modelRepo/UserProjects). They are public, so the harness refers to them there and nothing is copied here.

| Project | Files | Size |
|---|---|---|
| 134, mitral valve (Aslan et al., arXiv 2509.22865) | `P2Prolapse_Mitral.feb`, `Dilation_Mitral.feb` | 7,442 and 12,376 nodes |
| 136, pulmonary valve deployment (Zelonis et al., arXiv 2507.06337) | Six deployments: two devices in three outflow tracts | 65,011 nodes for `RVOT1_TPV25.feb` |
| 153, atrioventricular valve chordae branching (Mangine, Laurence et al., Ann Biomed Eng 2026, doi 10.1007/s10439-026-04310-7) | `Parametric_Mitral.feb`, `Parametric_Tricuspid.feb`, `Parametric_Annular_Dilation.feb`, `Patient_Mitral.feb` | 3,442 to 19,773 nodes; 112 to 501 trusses |

Read from the files: the valve models are Lee-Sacks quad4 shells with contact potential self-contact, nonlinear spring chordae, pressure and mass damping, in implicit dynamics. In the device model the frame is isotropic elastic on tet4 elements with its modulus on a step load curve, the vessel is uncoupled HGO on hex8 and penta6 elements with a local material axis, and the crimping tubes are neo-Hookean tri3 shells driven by `normal displacement`.

The inputs of project 153 are quad4 shell valves with `linear truss` chords in two or three parts, and they name part lists: mass damping on the chord parts as `elem_set="@part_list:Name"` in all four, and the surfaces of the contact pair in `Patient_Mitral.feb` ([model.md](model.md), section 4). All four pass the coverage report and build (`tests/test_model_repository.py`, which reads them from the folder named in `FEBIO_MODEL_REPOSITORY` and is skipped without it). `Parametric_Mitral.feb` was run to its end, with FEBio's value in every area of choice, and compared with FEBio 4.13.0 (`e4df3f8`, the pinned build) at the last state, time 0.01: the displacement agrees within 0.006 percent of the largest (13.33 mm) at the 102 nodes of the reference, and the force of each of the 144 chords within 0.36 percent of the largest (791 and 851 in the two parts); measured on December 1, 2026 (on November 30, before later changes to the package: 0.07 and 0.16 percent). Both codes cut the time step back from the input's 1e-4 through most of the run, at different steps: FEBio took 550 steps and 7,068 iterations in 2 hours 42 minutes on one thread, this code 590 steps and 7,322 iterations (585 and 6,403 on November 30). The time is that of the linear solve. On one Quadro RTX 8000 the run takes 159 s with cuDSS on the pattern that only grows (`"cudss-padded"`: 157 analyses and 1,119 factorizations, 12 s and 22 s of the run), 195 s with `"cudss"`, and 1,057 s (17.6 minutes) with `"direct"`, which without cuDSS is SciPy's sparse LU on one CPU core while the GPU waits; the step and iteration counts and the differences from FEBio are the same with all three to the digits given here. The test runs with `"cudss-padded"` and is skipped when nvmath-python and CuPy cannot be imported, on the expectation that those who run the comprehensive tier on a GPU have cuDSS installed; it prints a line every 50 time steps and takes 142 s. cuDSS is in the optional `gpu` extra, not a required dependency ([linear_solve.md](linear_solve.md), section 6). On CPU the run took 34 minutes on November 30. So the comparison is between two solutions on different time grids, at 0.5 percent for displacement and 1 percent for chord force in the test, and the step and iteration counts are not compared. The reference, a short record of FEBio's last state, is in `references/model_repository/` with the script that makes it; the input itself is not copied. The other three inputs have been built and not run to the end.

With `--preset febio_warp` (run once, not held by a test): `Parametric_Mitral.feb` was run to its end on December 4, 2026, at commit `9ae8019` (the package as merged in `405da8f`), on one Tesla P100 with cuDSS: 130 steps and 804 iterations, of which 29 steps were retried (each cut back by the R_out rule, a node moving more than R_out in one iterate), in 52 s of wall time. Against the FEBio 4.13.0 reference above, at the last state (`tools/compare_with_reference.py`): the displacement differs by 0.38 percent of the largest at the nodes of the reference, and the chord force by 0.64 percent (Chordae_AL) and 0.33 percent (Chordae_PM) of the largest of the part. The preset's smooth contact is another contact model than FEBio's, so differences of this order are expected and its step and iteration counts are not FEBio's to compare with. The device is not the one of the timings above, and the times are not compared.

## Step 2: references

`references/small_problems/make_references.py` runs FEBio on an input and stores the logged data with the FEBio version, a description of the build, and the hash of the input file. A reference is valid only for the input whose hash it carries. The script records what FEBio produced and checks nothing.

References for the 22 small inputs are in `references/small_problems/febio/`. They come from provisional FEBio 4.13.0 builds from source (commit `552138d`, no MKL) and are labelled as such. The three added on November 25 come from a second build of the same commit and options, which reproduced the 17 earlier references exactly. The two chord networks added on November 27 come from a build at commit `e4df3f8` with the same options, as do the fifteen added since: each stored reference records its build, and 20 of the 37 are from `552138d` and 17 from `e4df3f8`.

What a pinned build needs:

- **An official FEBio release.** The provisional build is adequate for the small inputs and should not be the reference of record.
- **Pardiso (Intel MKL).** The open device model and the valve dilation model use a non-symmetric stiffness, which FEBio's fallback solver does not support. About one in six of the suite inputs tried on the provisional build stopped for the same reason or for memory.
- **A version that reads the open valve files.** Current FEBio source stops on both at `<laugon>PENALTY</laugon>` in the contact potential block.

Notes for reading a reference:

- Log data carries 12 significant digits and plot files are single precision, so agreement can be shown to about 1e-11 from the log and 1e-7 from a plot file, and no tighter.
- Element log variables are averages over the element's integration points. They are point values only where the deformation is uniform.
- The 21 tangent log variables are read by position: value n is entry (n % 6, n // 6) of the 6x6 in the order xx, yy, zz, xy, yz, xz.
- A reaction force is logged for a prescribed degree of freedom, not for a fixed one.

## Step 4: tolerances

Set per case, with a recorded reason, and never chosen to make a case pass. In double precision the floor is the precision of the reference. Single precision is looser and reported separately.

Thin shells are a case where the floor is the conditioning, not the log: the closed-form shell inputs `sh_cf_*` (docs/design/elements.md, section 6) at t = 0.1 agree with FEBio to about 3e-9 of the displacement and 3e-6 of the stress, and FEBio-Warp's CPU and GPU solutions differ from each other by as much. Those inputs also add a third reference beside FEBio, the closed form, so a case can tell a port difference from a property of the element.

One measured guide: the suite stores its values separately for Linux, macOS and Windows. Of 563 problems with a value on all three, 446 are identical, 28 differ by more than 1e-6, and 8 by more than 1 percent. A tolerance tighter than FEBio achieves between its own platforms on a problem is not meaningful for that problem.

## What is needed

- The input reader, first (on `main`, pull request 5).
- An official FEBio release with Pardiso that the harness can use to generate references. Until then: FEBio 4.13.0 built from source at `e4df3f8`, without MKL for the stored small references and with MKL Pardiso for timings and the larger runs.
- For the two open application models to start with (`P2Prolapse_Mitral.feb` and `RVOT1_TPV25.feb`): the FEBio version they were run with, and one completed run of each to check a reference against. For the mitral input the stored run is FEBio 4.9.0 and ends in an error at time 0.0135, as does 4.13.0 ([contact_in_run.md](contact_in_run.md), decision K9); a completed run is still wanted.

## Order of inputs

Agreed since this note was first written. The inputs are taken in this order:

1. The FEBio test suite, for each feature on its own.
2. The open user project models in the FEBio model repository, for the applications.
3. Small generated inputs, each mirroring a suite problem or a setting of an open model, only where neither of the first two has a case that fits.

Pilot-phase examples are not used for testing. The [remaining areas note](remaining_areas.md) lists, area by area, the suite problems that fit and what the suite lacks.

## Initial explorations

| Explored | Result |
| --- | --- |
| A survey of the FEBio test suite by material, element, contact and load | 549 inputs classified; coverage table above |
| Twenty-two small inputs with FEBio references | Stored, from a provisional build |
| Material-point comparison with FEBio | Twenty-two cases agree to 1e-10 (twelve until December 1) |
| How far FEBio agrees with itself across platforms | Of 563 suite values, 446 identical on all three platforms |
| The open application models on current FEBio source | Both valve files stop at `laugon` in the contact potential block |
| What the suite inputs offer for comparison | One of the 374 solid-module inputs requests log data; the suite's stored results are counts and one value |
| A suite problem run in FEBio-Warp and compared | The single-element and small-mesh cases, through the run path and the command line; 31 suite problems against the suite's stored step count, iteration count and solution norm (`tests/test_febio_suite.py`; 23 on November 28), and, for suite `co62` and the small output cases, against the fields of FEBio's plot file (`tests/test_valve_outputs.py`). There is no general runner, and the suite stores no plot file |

## Decision points

IDs follow the scheme of the design set (V for verification).

| ID | Decision | Options | Proposed | For | Detail |
| --- | --- | --- | --- | --- | --- |
| V1 | The FEBio build references are pinned to | (a) An official release with Pardiso. (b) A source build, as now | (a). The source build is adequate for small inputs only | Steve | Question 1 |
| V2 | Suite input files | (a) Referenced by commit, not copied. (b) Stored here | (a), since the suite repository has no license file | Steve | Question 2 |
| V3 | Where larger references live | In git, or outside it once fields are compared | Open | Steve, MJ | Question 3 |
| V4 | How a suite problem is compared | Plot file from the pinned build on the unmodified input (single precision), or a copy with log data added (12 digits) | See decision O1 in the [output note](output.md#5-decision-points) | Steve | |
| V5 | Tolerances | Set per case with a recorded reason, never tighter than FEBio achieves between its own platforms | As stated under "Step 4" | Steve | |
| V6 | Checking gradients, which FEBio does not provide | Finite differences of FEBio-Warp, closed forms, differences of two FEBio runs, the suite's optimization problems | See decision S6 in the [sensitivity note](sensitivity.md#6-decision-points) | Steve, Warp team | |

In the [work plan](work_plan.md) the comparison runner is item C of the spine. It can start before the other drafts settle, and every work package uses it as its definition of done.

## Questions

1. Which FEBio release should references be pinned to?
2. The test suite repository has no license file. May its input files be stored here, or should they stay referenced by commit?
3. Where should larger references live once fields are compared? Small ones are in git now.

## Next steps

1. Input and output: read a FEBio input file into FEBio-Warp (on `main`, pull request 5).
2. Then steps 3 and 4 of the harness, starting with the simplest suite inputs FEBio-Warp can run. Started: 31 suite inputs against the suite's stored values (November 29); fields against a plot file are compared for suite `co62` and the small output cases (`tests/test_valve_outputs.py`); a general runner is next.
3. Regenerate the stored references on an official FEBio release.
