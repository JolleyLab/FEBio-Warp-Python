# Verification against FEBio

How FEBio-Warp is checked against FEBio: a FEBio input is run once in a pinned FEBio build, the
result is stored as a reference, the same file is run here, and the two are compared at a stated
tolerance. Nothing here checks FEBio itself. [testing.md](testing.md), section 8, says how much to
run and when; [tests/README.md](../../tests/README.md) says how to run the tests, the tiers and the
optional inputs. The areas are described in their own notes: [materials.md](materials.md),
[elements.md](elements.md), [model.md](model.md) (the reader and the coverage report) and
[valve_workflow.md](valve_workflow.md) (the open valve inputs).

The form and its rules are in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **Three sources of inputs, in this order:** the FEBio test suite, for each feature on its own;
  the open projects of the FEBio model repository, for the applications; small generated inputs,
  each mirroring a suite problem or a setting of an open model, only where neither of the first two
  has a case that fits. Pilot-phase examples are not used for testing.
- **Four levels:** a material point, an element or small mesh through the run path, a suite
  problem (its stored counts and norm, or a plot file), and an application input (the last state
  of a FEBio run).
- **No bitwise agreement.** Every comparison has a tolerance set per case with a recorded reason,
  and an iteration count may carry an allowance (section 5).
- **FEBio's value in every area.** A comparison with FEBio 4.13.0 uses `**FEBIO_4_13`, or at
  least `contact="febio-4.13"`; one with FEBio develop the default, `contact="febio-dev"`
  (`analysis/choices.py`). The preset (`FEBIO_WARP`, smooth contact) is compared only at
  tolerances that allow for another contact model.
- **Forward results only.** FEBio has no gradients; gradient checks are V6.
- **Not built:** a field runner on the run path of `analysis/steps.py`. `tools/compare_with_febio.py`
  runs FEBio and this code on an input and compares displacement and stress from the two plot
  files, but it uses the older static path (`analysis/static.py`: full Newton, no line search), so
  it does not reach dynamics or contact. No test holds it and no module imports it.

## 2. How it runs

```mermaid
flowchart TB
    input([".feb input<br/>suite problem, small input, or open model"])
    input --> febio["Pinned FEBio build<br/>run once"]
    febio --> ref[("Stored reference<br/>logged data or last state, FEBio version, build, input hash")]
    input --> fw["FEBio-Warp<br/>reads and runs the same file"]
    ref --> cmp{"Compare at a stated tolerance"}
    fw --> cmp
    cmp --> pass["Pass"]
    cmp --> known["Known difference<br/>(deviations.md row)"]
    cmp --> notyet["Not yet runnable<br/>(coverage report)"]
```

A reference is valid only for the input it was made from, whose SHA-256 hash it records. An input in
this repository is held by Git, and tests do not check its hash; a changed input comes with a new
reference. A test of an input from outside skips on another hash, with CRLF line endings read as LF.

## 3. The inputs

### 3.1 The FEBio test suite and its scoreboard

The suite (https://github.com/febiosoftware/TestSuite, commit `986005f`, 549 inputs, 374 of the
solid module) is read from the checkout named in `FEBIO_TEST_SUITE`; nothing of it is copied here
(V2). For each problem it stores, from FEBio run with `-task=test`, the number of time steps, the
number of equilibrium iterations and the L2 norm of the solution at the free degrees of freedom
after the last step (`code/linuxGoldStandards.py`). One of the 374 solid-module inputs requests log
data, and the suite stores no plot file, so counts and one norm are what it offers.

`references/febio_suite/survey.py` classifies each suite input by material and writes
`coverage.json`; which inputs run today is answered by the coverage report
(`python -m febio_warp inspect <input>`, [model.md](model.md), section 4).

**The scoreboard.** `tools/suite_scoreboard.py` runs the coverage report over every solid-module
input, runs each runnable one with `**FEBIO_4_13` (the direct solve, then CG if that fails), and
classifies its row against the stored values at a relative norm tolerance of 1e-4:

| Result | Meaning |
| --- | --- |
| `counts` | FEBio's steps and iterations, observed equal in this run, and the norm agrees |
| `norm` | The norm agrees on another path (counts differ) |
| `differs` | The norm differs beyond the tolerance |
| `unstored` | The suite stores no values for it |
| `failed` | The run stopped |

The stored records are `references/febio_suite/scoreboard_cpu.json` and `scoreboard_gpu.json`
(Quadro RTX 8000, cuDSS); each names its commit and suite commit, and
[references/febio_suite/README.md](../../references/febio_suite/README.md) gives their totals and
when they are rewritten. `--compare` exits with 1 when a runnable input is refused, or one whose
norm agreed no longer does; a move between `counts` and `norm` is listed and is not an error. A
change to shared code runs it before a merge ([testing.md](testing.md), section 8). Why a row is
not `counts` (`di03`, `mi31`, `sh58`, `sh52`; `sh05` on a GPU) is in section 5 and at the test.
`bt04` differs as far as [beams.md](beams.md), section 9, says it can be held. `ms04` differs on the
scoreboard only: the suite's norm counts a rigid body's translation from the start of the step, and
the test compares it so ([rigid_bodies.md](rigid_bodies.md), section 13; [deviations.md](deviations.md),
row 8r). `ma61` takes 199 iterations against FEBio 4.13.0's 195 with the norm 1.4e-6 from its value:
4.13.0 has another Yeoh tangent. FEBio develop from `ac168ad` takes 199 and gives our norm
([deviations.md](deviations.md), row 8i).

The scoreboard is a tool for the working loop; the lists in the tests are the record of what is
verified (section 6).

### 3.2 Small inputs where the suite is thin

`references/small_problems/inputs/` holds generated FEBio 4.0 inputs, each mirroring or extending a
suite problem or a setting of an open model, with generated geometry only.
[Its README](../../references/small_problems/README.md) lists each family, its generator, its
FEBio build and the test that compares it. They exist because the suite is thin where the valve
and device models are specific: isotropic Lee-Sacks has no suite input, and the contact potential,
mass damping, `normal displacement`, penta6 and the uncoupled HGO have one each.

### 3.3 The open projects of the FEBio model repository

The open application models in the [FEBio model repository](https://repo.febio.org/modelRepo) are
public and large, so they are referred to there and not copied. Tests read them from the folder
named in `FEBIO_MODEL_REPOSITORY` (`project_<number>/` with the files as downloaded) and skip
without it, without the file, or on another hash (line endings aside).

| Project | Paper | Inputs | State here |
| --- | --- | --- | --- |
| 134, mitral valve repairs | Aslan et al., Ann Biomed Eng 2026, doi 10.1007/s10439-025-03959-w (arXiv 2509.22865) | `P2Prolapse_Mitral.feb` (closure), `Dilation_Mitral.feb` (step 1 of the edge-to-edge clip) | `Dilation_Mitral` held against FEBio develop (`Project134`); `P2Prolapse_Mitral` runs and is compared with FEBio's stored results up to time 0.0135 ([contact_in_run.md](contact_in_run.md), K9) |
| 136, pulmonary valve deployment | Zelonis et al., arXiv 2507.06337 | Six deployments: two devices in three outflow tracts (`RVOT1_TPV25.feb` and others) | Read; not runnable: the coverage report refuses a part with no rows in the material's `ElementData` `mat_axis` record, whose axes FEBio leaves undefined |
| 137, FINESSE | Laurence et al., Ann Biomed Eng 2025, doi 10.1007/s10439-024-03637-3 | `FINESSE_Mitral.feb`, `FINESSE_HLHS.feb`, `FINESSE_CAVC.feb` | Agree with FEBio, whose runs are of copies with `laugon` 0 (section 4; [shape_enforcement.md](shape_enforcement.md)) |
| 152, pulmonary valve sensitivity and patch positioning | Maheshwari, Wu et al., J Mech Behav Biomed Mater 2026, doi 10.1016/j.jmbbm.2026.107642 (arXiv 2601.05410) | `sensitivity_baseline_sim.feb`, `pericardial_patch_location_1_stiffness_1.feb`, `pericardial_patch_location_2_stiffness_1.feb` | Read; no FEBio reference yet ([references/model_repository](../../references/model_repository/README.md)) |
| 153, atrioventricular valve chordae branching | Mangine, Laurence et al., Ann Biomed Eng 2026, doi 10.1007/s10439-026-04310-7 | `Parametric_Mitral.feb`, `Parametric_Tricuspid.feb`, `Parametric_Annular_Dilation.feb`, `Patient_Mitral.feb` | All four pass the coverage report and build; `Parametric_Mitral` held against FEBio 4.13.0 and develop (`Project153`) |

What each valve input asks for is in [valve_workflow.md](valve_workflow.md), section 1, and the
clip input against FEBio in its section 7.

`references/model_repository/make_reference.py` writes one short record of FEBio's last state
per input ([its README](../../references/model_repository/README.md) lists the fields). With
`--reuse --ran` it reads a run FEBio made on an edited copy, for an edit that changes how FEBio
iterates and not the problem (`tangent_scale`), and records the edit.
`tools/compare_with_reference.py` computes the measures the tests use.

## 4. References, and what FEBio writes, by our reading

**Builds.** New references and readings of FEBio's source are from FEBio develop at `32f11dd1`,
built from source with MKL Pardiso, one thread (V1). FEBio 4.13.0 at `e4df3f8`, built the same way,
is used only for `--preset febio_4_13` and its stored references, in `febio/`, one of which is
remade with it when its input changes. `tools/build_febio.sh` makes either build, each in its own
folder. The develop pin is interim, until the next FEBio release. Each stored reference names its
build and is not remade for the build string alone; a reading in a note holds at the commit it names.

| Commit | Solver, threads | Serves | References |
| --- | --- | --- | --- |
| `e4df3f8` (4.13.0) | skyline, one | `--preset febio_4_13` | 403, and `Parametric_Mitral` |
| `552138d` (4.13.0) | skyline, one | the same | 20 |
| `e4df3f8` (4.13.0) | Pardiso, one | the same | 88 |
| `e71ed38` (develop) | Pardiso, one | the slide-line tangent | 2 |
| `a2a2bdac` (develop) | Pardiso, 8 | `--preset febio` | 76, and `Dilation_Mitral` |
| `a2a2bdac` (develop) | Pardiso, one | the same | 17, and `references/settled_state/` |
| `2be6e71` (develop) | Pardiso, one | `Arruda-Boyce` | 1 |
| `32f11dd1` (develop) | Pardiso, one | `R0_min` of the contact potential, `Yeoh`, must points that repeat | 5 |
| `32f11dd1` (develop) | Pardiso, 8 | `Parametric_Mitral` on the preset of this code | that input |

The 100 develop references with log records, against a new run of `32f11dd1` on one thread: 91 agree
within 1e-10 of a record's largest value and 8, all mini clips, within 3e-7. The other,
`sa_mc_clip_c`, depends on the order of summation: `a2a2bdac` with one and with two threads differs
from itself as much as from `32f11dd1`.

Where a term's stiffness is not symmetric and the
input asks for symmetric storage, Pardiso keeps the lower triangle and skyline the upper, so
iterations can differ by a few; the references of the rigid cases in that position were remade with
Pardiso.
The references of FEBio develop are in `references/small_problems/febio_dev/`. Among what changed
after 4.13.0, in what this package has: the contact potential and the edge-to-surface contact
potential integrated over the reference configuration (`95d1998a` and `a2a2bdac`), the stiffness of
mass damping and the sign of the body force stiffness on shells (`95263fa`), the slide-line
linearization (`e71ed38`, the build of two references), the coefficients of `Arruda-Boyce`
(`2be6e71`, the build of one reference), the Euler angles of rigid bodies
(`df85bba`), `R0_min` of the contact potential per point pair (`f1a2b86`), the Yeoh tangent
(`ac168ad`), and the ranges of four materials ([deviations.md](deviations.md), row 8ac).
`make_references.py` records what FEBio produced, with its version, build and the input's hash,
and checks nothing.

**Reading a reference.**

- Log data carries 12 significant digits and the plot file is single precision, so agreement can
  be shown to about 1e-11 from the log and 1e-7 from a plot file, and no tighter.
- An element log variable is the average over the element's integration points; it is a point
  value only where the deformation is uniform, which is why the material-point inputs put FEBio's
  `prescribed deformation` (`FEBCPrescribedDeformation`) on every node of one hex8.
- The 21 tangent log variables are read by position: value n is entry (n % 6, n // 6) of the 6x6,
  in the order xx, yy, zz, xy, yz, xz.
- An uncoupled material logs the total stress and tangent; the comparison adds the volumetric part
  as `FEUncoupledMaterial::Stress` and `::Tangent` do.
- A reaction force is logged for a prescribed degree of freedom, not for a fixed one.
- `laugon` of a contact potential is a hidden integer (`FEContactPotential.cpp`, line 162 at
  `e4df3f8`): FEBio 4.13.0 and develop `a2a2bdac` stop on the word `PENALTY` there with "invalid
  value", and `P2Prolapse_Mitral.feb`, `Parametric_Annular_Dilation.feb` and the three FINESSE
  inputs of project 137 have that word (FEBio 4.9.0 read it). FEBio's commit `be761a8a1`, before
  4.13.0, gave each interface its own `laugon`. In
  `Dilation_Mitral.feb` the word is on the two `sticky` interfaces, which read it, so FEBio 4.13.0
  runs that input as published. This code reads `PENALTY` as 0 in a contact potential (row 5b of
  [deviations.md](deviations.md)); FEBio runs of the other inputs are of a copy with `0` there.

## 5. Tolerances

A tolerance is set per case with a recorded reason at the test, never chosen to make a case pass,
and never bitwise or to the last digit. In double precision the floor is the precision of the
reference: 1e-10 relative for log data (material points, small inputs), 1e-6 of the largest value
for a plot variable (`PLOT_RTOL` in `tests/test_valve_outputs.py`). Single precision is looser and
reported apart ([materials.md](materials.md), section 3.9).

Where the comparison is to FEBio's convergence tolerance and not to round-off, the test says so:

- **A suite norm on another path.** FEBio ran BFGS and this code full Newton (`NORM` in
  `tests/test_febio_suite.py`): the norm to FEBio's tolerance, 1e-5 or 1e-6.
- **Counts.** A count is a sum of decisions at thresholds, so "equal" means observed equal in a run.
  An allowance holds where round-off moves a decision: 2 iterations on every device for FEBio's
  strategy (`ITERATION_SLACK_WITH_UPDATES`); for `sh58`, 2 on CPU and 24 on CUDA, with a norm limit
  of 2.5e-4 on CUDA, because the residual is summed by many threads in an order that varies
  ([linear_solve.md](linear_solve.md#repeatability-from-run-to-run) has the range and the
  cause; row 7a of [deviations.md](deviations.md)). For `di03` and `mi31` the iteration count is not
  asserted, as FEBio's own builds differ from each other there (`ROUND_OFF`).
- **A zero solution.** `sh52` and `mi16` end at zero, so the stored norm is what FEBio's iteration
  leaves at its tolerance and is not compared.
- **Thin shells.** On the closed-form inputs `sh_cf_*` the floor is the conditioning, not the log:
  CPU and GPU differ from each other by as much as from FEBio. Those inputs add the closed form as a
  third reference, which tells a port difference from a property of the element
  ([elements.md](elements.md), section 6, "Shells against closed forms").
- **An application input.** Two runs whose time steppers cut back at different steps are solutions
  on different time grids: fractions of the largest displacement and of the largest chord force,
  with the counts not compared (`Project153`). Against another contact model, the median over the
  reference's nodes and a ratio for the contact area (`Project134`).

A tolerance tighter than FEBio achieves between its own platforms on a problem says nothing for that
problem: of the suite values stored for Linux, macOS and Windows, most are identical and a few
differ by more than 1 percent
([findings/2026-11-24_suite-platform-agreement.md](../../findings/2026-11-24_suite-platform-agreement.md)).

## 6. Tests

What each compares. The numbers are in the tests, with their reasons.

| Test | Compares | Against |
| --- | --- | --- |
| `test_febio_agreement_material_point.py`: `MaterialPointAgreementTest`, `ChordAgreementTest` | Cauchy stress and spatial tangent of each `mp_*` input at the logged deformation and axes; the spring of `ch_chord_slack_tension` at FEBio's logged elongations | FEBio 4.13.0 log; `Arruda-Boyce` also develop's |
| `test_prescribed_deformation.py`: `FebioAgreementTests` | The same `mp_*` inputs through the run path | FEBio 4.13.0 log; `Arruda-Boyce` develop's |
| The area tests named in [references/small_problems/README.md](../../references/small_problems/README.md) | Logged nodal and element values, and iterations where stated, of each small input | FEBio 4.13.0 or develop log |
| `test_shell_closed_forms.py`: `FebioAgreement`, `ClosedForms` | Displacement and stress at every state of `sh_cf_*`; the closed form | FEBio 4.13.0 log; closed form |
| `test_febio_suite.py`: `SuiteProblems` | Steps, iterations and norm: `EXACT` (FEBio ran full Newton), `NORM` (norm only), `FEBIO_STRATEGY` (FEBio's BFGS path, `**FEBIO_4_13`), `ROUND_OFF` | The suite's stored values |
| Suite problems in area tests (`test_steps.py`, `test_dynamics.py`, `test_truss_and_spring_elements.py`, `test_tied.py`, `test_sliding_pair.py`, `test_sticky.py`, and the others that read `FEBIO_TEST_SUITE`) | The same three values, or FEBio's results stored by `held_reference.py` (`co42`) | The suite's stored values |
| `test_valve_outputs.py`: `ValveOutputTests` | Plot file layout and every requested variable of `vo_fold_with_chords`, contact gap and pressure facet by facet, suite `co62` | FEBio 4.13.0 plot file and log |
| `test_contact_febio_dev.py`: `FebioDevAgreementTests`, `SuiteCo62Tests` | The contact potential and edge-to-surface contact potential of the default law: logged values and iterations; `co62`'s 17 steps and its failure at time 0.9, as in FEBio develop | FEBio develop `a2a2bdac`; `32f11dd1` for the two `_r0_min` cases of the contact potential |
| `test_suite_scoreboard.py` | How `tools/suite_scoreboard.py` classifies a row, reads the stored values and lists changes | Made-up rows; three suite inputs |
| `test_model_repository.py`: `Project153` | The four inputs pass the coverage report; `Parametric_Mitral.feb` with `**FEBIO_4_13` on `"cudss-padded"`: displacement at the reference's nodes and over all nodes, and each chord's force, at the last state (comprehensive tier, GPU with cuDSS) | FEBio 4.13.0, `project_153_Parametric_Mitral.json` |
| the same: `Project153` on the preset | `Parametric_Mitral.feb` with `**FEBIO_WARP`: displacement and each chord's force at the last state; counts not compared (all tier, GPU with cuDSS) | FEBio develop `32f11dd1`, `project_153_Parametric_Mitral_febio_dev.json` |
| the same: `Project134` | `Dilation_Mitral.feb` on the preset (`FEBIO_WARP`): displacement in the median at the reference's nodes and over all nodes, the 95th percentiles of `s1` and `E1`, and the contact area as a ratio to FEBio's; counts not compared (all tier, GPU with cuDSS) | FEBio develop `a2a2bdac` on a copy with `tangent_scale` 1, `project_134_Dilation_Mitral.json` |

Each area also has closed-form tests that need no FEBio result, listed in its note.

## 7. Standing measurements

Runs no test repeats.

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| Linear solver of `Project153` | 159 s with `"cudss-padded"` (157 analyses, 1,119 factorizations), 195 s with `"cudss"`, 1,057 s with `"direct"` (SciPy's sparse LU on one core); the same counts and differences from FEBio with all three | `Parametric_Mitral.feb`, `**FEBIO_4_13` (590 steps, 7,322 iterations) | Quadro RTX 8000 | cuDSS of the `gpu` extra | not recorded | |
| FEBio's run of the reference | 550 steps, 7,068 iterations, 2 h 42 min | `Parametric_Mitral.feb` | CPU, one thread | FEBio 4.13.0, skyline | `e4df3f8` | |
| The preset against the reference | 130 steps, 804 iterations (29 retried by the `R_out` rule), 52 s; displacement 0.38 percent of the largest at the reference's nodes, chord force 0.64 and 0.33 percent of the largest of each part | `Parametric_Mitral.feb`, `FEBIO_WARP` | Tesla P100, cuDSS | | `9ae8019` | |

## 8. Decision points

| Id | Question | Decision | Decides |
| --- | --- | --- | --- |
| V1 | The FEBio build references are pinned to | FEBio develop from source at `32f11dd1` with MKL Pardiso, one thread, for new references and source readings; FEBio 4.13.0 at `e4df3f8` for `--preset febio_4_13` and its stored references. Open: whether an official binary release should become the reference of record | Steve |
| V2 | Suite input files | Referenced by commit and read from a checkout, not copied, since the suite repository has no license file ([open_questions.md](open_questions.md), "Suite") | Steve |
| V3 | Where larger references live | In git as short records: the last state of a model-repository run, and FEBio's plot file beside a few small inputs (`KEEP_FILES` of `make_references.py`). Open: where full fields of large runs go. Wanted: a completed FEBio run of `P2Prolapse_Mitral.feb` to make its reference from ([contact_in_run.md](contact_in_run.md), K9) | Steve, MJ |
| V4 | How a suite problem is compared | The stored steps, iterations and norm; fields where FEBio's plot file of the unmodified input is kept. See decision O1 of [output.md](output.md#5-decision-points) | Steve |
| V5 | Tolerances | Set per case with a recorded reason, never bitwise, never tighter than FEBio achieves between its own platforms (section 5) | Steve |
| V6 | Checking gradients, which FEBio does not provide | See decision S6 of [sensitivity.md](sensitivity.md#6-decision-points) | Steve, Warp team |
