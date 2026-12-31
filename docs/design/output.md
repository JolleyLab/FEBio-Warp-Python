# Output registry

How the variables a FEBio input asks for, in its plot file and its log file, are produced from a
State and written. The plot file format and the results store are in [model.md](model.md), the
levels of each step in [steps.md](steps.md), the contact outputs of a run in
[contact_in_run.md](contact_in_run.md). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **One table says what is written.** `output/registry.py` maps FEBio's plot variable name to its
  FEBio class, dictionary section, type, storage format and producer. The plot file writer
  (`io/xplt.py`), the VTKHDF writer (`io/vtkhdf.py`) and the coverage report read it.
- **Log data is written as FEBio writes it** (`output/logdata.py`), to the files the records name or
  to the log file.
- **Outputs follow FEBio's definitions, also where they surprise**: the gap of a contact potential
  is not the smallest distance (section 3.2); the log's `Ux`, `Uy`, `Uz` are stretches (section
  3.3).
- **Nothing of ours goes into a FEBio file** (section 3.5).
- **Refused**: `PLOT_MINOR_ITRS`, `PLOT_AUGMENTATIONS`, `PLOT_NEVER`, and a `plot_range` FEBio
  would apply. Reported as not followed, and the run proceeds: `OUTPUT_MINOR_ITRS`, `output_stride`
  other than 1. A name without a producer is "not written" in the coverage report, and the run
  proceeds.

## 2. From a State to a file

```mermaid
flowchart LR
    state(["State at an output time"]) --> prod["Terms: kernels on the device"] --> host["StateResult on the host"]
    host --> reg["Registry<br/><i>output/registry.py</i>"] --> files[".xplt, VTKHDF"]
    host --> logt["Log names<br/><i>output/logdata.py</i>"] --> log["Log and data files"]
    reg --> cov["Coverage report: not written"]
    logt --> cov
```

## 3. What is written

### 3.0 Which states: the plot and output levels

FEBio at `e4df3f8` (`FEBioModel::WritePlot`, `WriteData`, `FEBioLib/FEBioModel.cpp`): every event
reads the level of the step that runs. `PLOT_MAJOR_ITRS` writes at each converged time step;
`PLOT_MUST_POINTS` at must points, which need a time stepper (`isMustPoint`); `PLOT_STEP_FINAL` at
`CB_STEP_SOLVED`; `PLOT_FINAL` once at `CB_SOLVED`, with the last step's level. The `OUTPUT_*`
levels follow the same events. Time zero: with one step it is written at `CB_INIT` when the step has
a time stepper, `plot_range` starts at 0 or `plot_zero_state` is 1; with several steps when the
first step is activated, whatever those settings.

The run (`analysis/steps.py`, `run`) selects `Results.states` and `Results.log_states` by these
rules; the single-step runner (`compiled.py`, `analysis/static.py`) follows the same levels. The
States kept for a restart or the adjoint are every converged time step whatever the level, except under `PLOT_MUST_POINTS`, which keeps time
zero and the must points.
`Results.iterations` holds the iterations of every time step, for `tools/measure_newton.py` and
`tools/suite_scoreboard.py`. `tests/test_output_levels.py` compares the `bk_levels_*` cases of
`generate_tpvr_readers.py` (readers for the model repository's project 152 inputs) with FEBio.

`plot_stride` is followed where the plot file is written (`results.py`, `PlotStride`;
`Results.plotted`): with `PLOT_MAJOR_ITRS`, converged time step n of an analysis step is written when
`(n - nmin) % plot_stride` is 0, `nmin` the first number of `plot_range`, or when it is a must point;
the last state of a run is always written, the end of an earlier step only by the rule (a run that
fails: [deviations.md](deviations.md), row 8u).
`Results.states`, the VTKHDF file and the log keep every state (`tests/test_plot_stride.py`).

FEBio applies `plot_range` (`FEBioModel::WritePlot`) only to a step without a time stepper. The
coverage report marks a range as without effect beside a time stepper and refuses one FEBio would
apply (`tests/test_plot_range.py`).

### 3.1 Plot variables

Type and format are FEBio's, read from each class's constructor in `FEBioMech/FEBioMechPlot.h` and
checked against a FEBio 4.13.0 plot file (`tests/test_output_registry.py`). The 42 variables are in
`output/registry.py`, each with its FEBio class, type, format and a comment on its producer. Nodal:
displacement, reaction forces, nodal velocity and acceleration, rotation. Element means: stress,
strains, relative volume, energies, velocity. Per facet: contact gap, pressure, traction. One per
surface or rigid part (`FMT_REGION`): contact area and force, surface reaction force, ten rigid
variables. Plus the spring, truss and beam domain variables. `shell thickness` at time zero is the
input's thickness.

The open mitral closure input asks for `displacement`, `stress`, `relative volume`, `Lagrange
strain`, `shell thickness`, `contact gap`, `contact pressure` and `discrete element force`; project
136, file 3599 (`RVOT1_TPV25.feb`) for the same seven without the spring force, plus `reaction
forces`.

Followed from FEBio's file:

- **Springs are domains**: a line2 domain per `<discrete>` entry after the parts, numbered on from
  the largest element ID, with an element set per discrete set.
- **A domain without a variable is left out**, not written as zeros (a rigid part has no `stress`).
  A variable the results hold for no state is not listed.
- **Surface variables cover every surface of an interface**: zeros on the secondary of a
  single-pass `sliding-elastic`; pressure and a zero gap on the secondary of a contact potential.
- **`surface reaction force` is written for the surface a request names**, one entry per request; a
  request without one is listed with no values. A face held by `zero displacement` sums to zero, as
  FEBio's reaction is zero at a fixed component (`tests/test_surface_reaction_force.py`).

### 3.2 Gap, pressure and area of a contact potential

Read from `FEContactPotential.cpp` at `e4df3f8` and confirmed facet by facet against FEBio 4.13.0
(`contact/gap.py`, `tests/test_valve_outputs.py`).

- **Pressure**: the magnitude of the traction at a point, the sum over the other points of the pair
  force per area times their weight.
- **Area**: the current area of the points whose traction is not zero, per surface
  (`FEContactPotentialSurface::GetContactArea`).
- **Gap**: set on the primary surface only, while FEBio builds its list of active element pairs. A
  point looks at each secondary element that no earlier point of its element has found, takes the
  first point of it that passes the tests (`R_out`, the normal test `w_tol`, `R0_min`), and keeps
  the smallest such distance; a point that finds no new element keeps zero. The points are taken in
  the order of FEBio's integration rule (`FEBIO_POINT_ORDER`, `contact/in_run.py`); the gap depends
  on it, the other outputs do not (`tests/test_contact_febio_dev.py`, `PointOrderTests`).

So the gap is not the smallest distance: a facet whose first point finds every element in range
has zero at its other points, and its value is near a quarter of a distance. It is followed because
the published post-processing reads it. With `contact="smooth"` the same rule runs on that form's
points and pairs, so its values are not FEBio's.

Two areas are kept: `results.surface[surface]["contact area"]`, FEBio's, which is written; and
`results.contact[interface]["reference contact area"]`, reference areas over both surfaces, the
limit of the soft area of `contact/objectives.py`. The mitral closure's areas against FEBio's are in
[contact_in_run.md](contact_in_run.md), section 8; open: with `contact="febio-4.13"` the area written here,
from current areas as FEBio's, is 93.9 against FEBio's 89.7, and the difference is not explained.

### 3.3 Log data

FEBio's `logfile` section as `FEBioOutputSection::ParseLogfile` and `DataRecord::Write`
(`FECore/DataRecord.cpp`, `e4df3f8`) have it, followed in:

- **Where rows go**: with `file=`, to that file under `*Step`, `*Time`, `*Data`; without, to the
  log file under `Data Record #n`. Files go in the log file's folder; a name that would leave it is
  reduced to its last part, where FEBio, and the FEBio-style command, follow it.
- **Numbers**: `delim`, 12 significant digits; with `format`, `%i`, `%l`, `%g` (6 digits), `%t`, and
  `%n`, which FEBio prints as the two characters `%s` and a line break in place of the text before
  it (`DataRecord::printToFormatString`).
- **Items**: node sets, element sets (parts, discrete sets, `@part_list:Name`), facets from 1, one
  row per surface. Except a `node_data` set whose ids do not run from 1 to N
  ([deviations.md](deviations.md), row 8m) and the item of a `surface_data` row (row 8q).
- **Step number**: time steps completed in the analysis step. **When**: section 3.0; written after
  the run from `Results.log_states`. The log file of `run` holds
  the records only; that of the FEBio-style command, the course of the run too (section 3.11).

The names are FEBio's log classes (`FEBioMech/FEBioMechData.cpp`), and several differ from the plot
names:

- **`Ux`, `Uy`, `Uz` are components of the right stretch U** (`FELogElemRightStretchX`).
- **`s1` and `E1` are the mean over the points of the principal value at each point**, by FEBio's
  closed form (`mat3ds::exact_eigen`).
- **`discrete element force` is the signed scalar**; the plot variable is the vector. `effective
  stress` is the von Mises norm of the mean stress. `J` of a linear truss is 1.
- **A spring of zero length has FEBio's unguarded values.** FEBio guards zero current length in its
  stiffness only; its plot and log variables use the node positions unguarded
  (`FEBioMechPlot.cpp`, `FEBioMechData.cpp`). A collapsed spring has length 0, elongation -L0,
  stretch 0, percent elongation -1, direction (0, 0, 0); one of zero rest length a stretch of inf,
  NaN while its length is zero too. FEBio prints `-nan` where this code prints `nan`
  (`tests/test_spring_outputs_and_gradients.py`).
- **`contact_traction` (face data) is not the plot variable**: the stress of the solid element under
  the facet times the normal (`FEContactSurface::GetSurfaceTraction`), zero on a shell or rigid
  facet, as built; refused on a facet of a solid part.

| Record | Names |
| --- | --- |
| `node_data` | `x`, `ux`, `vx`, `ax`, `Rx` and their `y`, `z` |
| `element_data` | `sx` to `sxz`, `s1` to `s3`, `Ex` to `Exz`, `E1` to `E3`, `Ux` to `Uxz`, `Fxx` to `Fzz`, `x`, `y`, `z`, `J`, `sed`, `devsed`, `effective stress`, `discrete element force`, `discrete element elongation`, `discrete element stretch` |
| `face_data` | `contact gap`, `contact pressure`, `contact_traction` (`.x`, `.y`, `.z`, `.norm`) |
| `surface_data` | `contact area` |
| `rigid_body_data`, `rigid_connector_data` | Section 3.7 |

A record with an unknown name or items that do not resolve is left out whole. `domain_data` and
`model_data` are not written.

**Which files `run` writes.** `python -m febio_warp run input.feb -o folder/name.xplt` writes the
plot file and, for a `<logfile>` that can be written, `folder/name.log` and the data files its
records name; without `-o`, in the input's folder. A log there that this program did not write
(FEBio's) is kept and the log data is not written, unless `--overwrite-log` (or
`write_logfile(..., overwrite=True)`). VTKHDF needs `--vtkhdf`.

### 3.4 VTKHDF

`io/vtkhdf.py` writes the requested registry variables in double precision. A VTK grid has no
surfaces and a cell array covers every cell, so a part without a variable holds zeros, `shell
thickness` is the mean over an element's nodes, a surface value sits on the element of its facet,
and springs are line cells after the parts. `FMT_REGION` variables (`contact area`, `contact
force`, `surface reaction force`, the rigid body variables) have no cell and are only in the plot
file. `axial force` is written on request (section 3.5).

### 3.5 Compatibility with FEBio Studio and the FEBio tools

Files written here are to be read by FEBio Studio and by scripts written for FEBio's files, with no
change. Three rules:

- **Every name, type and format is FEBio's**, read from a plot file FEBio wrote; a new variable
  comes with such a file.
- **The mesh section is laid out as FEBio's**, compared entry by entry (`tests/test_valve_outputs.py`).
- **No name of our own goes in a FEBio file.** The chord tension of a truss goes, with
  `--axial-force`, to the VTKHDF array `axial force` and a data file per truss part in FEBio's
  layout (`output/truss_force.py`; row A5 of [beyond_febio.md](beyond_febio.md)). From FEBio's own
  files it is N = s A lambda^(-2v): axial `stress`, input area, `truss stretch`, Poisson's ratio
  (`axial_force_from_febio`, `tests/test_truss_force_output.py`).

FEBio Studio's reader (the `fbs` module) sees in our plot files what it sees in FEBio's
(`tests/test_febio_studio_plot_files.py`; [model.md](model.md), section 7, "Results in FEBio
Studio"). Whether the window draws them is a check for a person.

### 3.6 Shell outputs: what FEBio writes and what is written here

Read at `e4df3f8`: the plot classes of `FEBioMech/FEBioMechModule.cpp`, their `Save` in
`FEBioMechPlot.cpp`, and `FEBioMechData.cpp`. Both shell domains followed, `elastic-shell` and
`three-field-shell`, are `FESSIShellDomain`s with two points through the thickness.

- **Written, as FEBio**: `stress`, `Lagrange strain`, `relative volume`, `shell thickness` and the
  log's element names, as means over all points; `element strain energy`, the sum of W detJ0 w
  (`_writeIntegratedElementValueT`, `FESSIShellDomain.cpp`); `sed` and `devsed` (the deviatoric
  energy of an uncoupled material, 0 for any other). `strain energy density` is listed with no
  value for a shell part: its `Save` returns false for a domain that is not solid.
- **Not written**, with FEBio's definitions:
  - `shell strain`, `shell relative volume`: the same numbers as `Lagrange strain` and `relative
    volume` for these domains (the EAS and ANS domains write their own `m_E`);
  - `shell director`: per element node, `d0 + u - s`; `nodal shell director`: `FENode::m_dt`;
    `shell displacement`: the `sx`, `sy`, `sz` degrees of freedom;
  - `shell top` and `bottom` `stress` and `strain`: extrapolated linearly from the two points
    through the thickness to the face (`writeShellElementValues`), then the mid-surface mean; their
    four `nodal` forms projected to the nodes (`writeShellNodalProjectedElementValues`);
  - `deviatoric strain energy density`, `specific strain energy`; `current element strain energy`,
    the integral of `m_Wt`, set only at alpha_f 1/2.

FEBio's `StrainEnergyDensity` is 0 for `viscoelastic` (`FEViscoElasticMaterial.h`) and `prestrain
elastic` (the base class), and so it is here, although this code defines an energy for `prestrain
elastic` (X5 of [patch_planning.md](patch_planning.md)).

**As built.** One kernel of the brick domain, inherited by the three-field domain
(`elements/brick_domain.py`, `_make_energy_kernels`), gives W, W_dev and W detJ0 w at every point
from the material's energy; for an uncoupled material on `three-field-shell`, W = W_dev + U(J) with
the point's J, as `FEUncoupledMaterial::StrainEnergyDensity`. Not produced (plot leaves the part
out, log writes 0): `uncoupled prestrain elastic`, a mixture with a prestrain or viscoelastic
material, a material without an energy, parts off the brick domain. FEBio's energy and this code's
agree for `isotropic elastic`, neo-Hookean and Mooney-Rivlin on the `en_` cases
(`tests/test_shell_energy.py`); solid parts are not compared. **Gradient**: the kernel is on the
tape through the displacement and the material parameters; `test_shell_energy.py`, `Gradient`,
checks it against differences of whole runs.

### 3.7 The outputs of the clip: rigid bodies, connectors, contact traction

Read in FEBio develop at `a2a2bda` (`FEBioMechPlot.cpp`, `FERigidBody.cpp`, `FEBioMechData.cpp`,
`FECore/FEMesh.cpp`); built in `output/rigid_data.py`; compared with that build on the `ou_*` cases
(`tests/test_clip_outputs.py`).

- **Plot, one vector per rigid part** (that of its body): `rigid position` (center of mass), `rigid velocity`, `rigid
  acceleration`, `rigid angular position` and `rigid rotation vector` (both the rotation vector),
  `rigid angular velocity`, `rigid angular acceleration`, `Euler angle` (unwrapped once per time
  step, where FEBio unwraps at every update), `rigid force` and `rigid torque` (the reaction).
- **Log**: `rigid_body_data`, 40 names `x` ... `R33`, items the material IDs;
  `rigid_connector_data`, 12 names `RCFx` ... `RCthz`, items the places among the nonlinear
  constraints, refused for a model with a Constraints section.
- **`contact traction`** (plot): compared for `contact potential`, `sticky` and frictionless
  `sliding-elastic`; `tied-elastic` written, not compared; `sliding-elastic` with friction not
  written.

Followed from FEBio: rigid velocity and acceleration by Newmark's update in every time step, output
or not, and over a restart (beta 1/4, gamma 1/2 in a static one), from the body at its center at time
zero, whatever its load curves start at (`tests/test_rigid_output_every_step.py`); a connector logs
zero force before it acts and its last force after its step; the contact potential's force is not in
the reaction of a moved body; a surface name finds the first surface of that name in reading order
(`FEMesh::FindSurface`), so a surface a load named first has no contact values; the state at time
zero has no values for a step's interfaces.
Not compared: the reaction of a moved body under sticky or sliding contact. The count of grasped
nodes is in `results.contact[interface]["attached nodes"]` and not written. **Gradient**: none; the
adjoint refuses the rigid system.

### 3.8 A run that fails

FEBio writes each state as it converges, so a failed run leaves the states before the failure.
Here, on any exit that is not a normal end, the run attaches the states to the exception
(`err.results`) with the last converged State (`err.state`); the command line writes the plot file,
the log data, `<output stem>.failed.npz` and, for a run file, the run's record, says so, and raises ([run_path.md](run_path.md),
section 3, "What a run hands back"). No VTKHDF or axial force file then.
One file that cannot be written, after a normal end too, is said and does not stop the others
(`tests/test_run_path.py`, `FailedRun`; `tests/test_run_handback.py`, `CommandLine`;
`tests/test_febio_command.py`, `AnOutputThatIsOpen`).

### 3.9 Outputs of the material points: F, position, velocity, acceleration, strain energy density

Read in FEBio develop at `a2a2bda`: `FELogElemDeformationGradientXX`, `FELogElemPosX`,
`FELogNodeXAcc` (`FEBioMechData.cpp`), `FEPlotElementVelocity`, `FEPlotElementAcceleration`,
`FEPlotStrainEnergyDensity` (`FEBioMechPlot.cpp`), `UpdateElementStress` of the domains and
`FEDomain::CreateMaterialPointData`.

- **`Fxx` ... `Fzz`, `x`, `y`, `z`**: means over the points of `m_F` and `m_rt`, which at alpha_f
  below 1 are at alpha_f x + (1 - alpha_f) x_n, the configuration the stress is evaluated at. Here a
  brick domain kernel at `State.domain_u`, mean on the device.
- **`velocity`, `acceleration`** (plot, element): means of `m_v`, `m_a`, alpha_f v + (1 - alpha_f)
  v_n and alpha_m a + (1 - alpha_m) a_n, set in a dynamic step only and kept through a following
  static one; the three-field solid sets them in every step. None on a rigid part, truss, beam or
  spring. Here `State.domain_v`, `State.a_mass`, and `Term.static_velocity_update`.
- **`ax`, `ay`, `az`**: `FENode::m_at`, zero in a static step, the predictor's value after a
  dynamic one.
- **`strain energy density`**: the log's `sed`, on solid parts only.

Followed:

- a rigid part's points are never updated (`FERigidSolidDomain::Update`): F the identity, position
  the reference one;
- `m_v`, `m_a` are set only when `m_update_dynamic` is on, a dynamic step;
- `FELinearTrussDomain::Update` sets `m_rt`, `m_v`, `m_a` and never `m_F` or `m_J`: F the identity,
  `J` 1, position the middle of the ends;
- at time zero no update has run, and a shell's position is that of `CreateMaterialPointData`, the
  mean of its nodes, not of its points through the thickness.

Not built: F and position on a beam or spring, where FEBio has values; such a record is
not written. Solids through `warp.fem` have none of these. Compared on the `oe_` cases and suite
`dy10`, `dy14` (`tests/test_element_outputs.py`). **Gradient**: F and position are kernels with
declared inputs and outputs, as the strain is (`tests/test_strain_and_contact_output.py`
differentiates the strain); no gradient test covers them.

### 3.10 Contact force, and the nodal force of a term

Read at `e4df3f8`: `FEPlotContactForce`, `FEPlotContactPressure`, `FEPlotContactTraction`, and
`FESlidingElasticSurface::GetContactForce`, `GetContactTraction`,
`FESlidingElasticInterface::LoadVector`, `UpdateContactPressures`.

- **`contact force`**: one vector per surface, `m_Ft`, which `LoadVector` zeroes and sums, on the
  primary over the points with `pn` not zero of `t J w`, on the secondary minus that. FEBio writes
  no nodal contact force. Built for `sliding-elastic` against a fixed target, penalty and augmented
  (`contact/sliding_elastic.py`).
- **`contact pressure`**: the facet mean of `m_Ln = Lm + eps g`. **`contact traction`**: the mean of
  `m_tr`, `-nu Ln` without friction.

FEBio does not update after the last augmentation, so the three hold the values of the last
residual with the multipliers from before it, as `SlidingElasticAugmented.surface_data` keeps them
([deviations.md](deviations.md), "The contact pressure, traction and force of a sliding-elastic
interface after an augmentation"). At time zero: zero force, pressure and traction.

**The nodal force of a term**, an addition: `Term.nodal_force(state)` (`assembly/system.py`), the
force a term applies at the nodes in the residual's sign; by default its residual after an update
at `state`, and for `SlidingElasticAugmented` the force of the last residual. Its sum over the
primary surface is `contact force` (`tests/test_sliding_elastic_outputs.py`, with FEBio's plot
files of the inputs of [shape_enforcement.md](shape_enforcement.md), section 7).

### 3.11 The log of the FEBio-style command

`febio_command.py` runs an input as FEBio is called (`-i`, `-o`, `-p`), over `run`, and writes one log
file as FEBio does: each data record after the line of its time step, as the run goes. The lines
other tools read have FEBio's words, written from the events of the run (`results.py`,
`TimeStepConverged`, `TimeStepFailed`); the module lists them. It writes over an existing log, as
FEBio does, once the first analysis step begins; `run` keeps a log it did not write
(`tests/test_febio_command.py`; [deviations.md](deviations.md), rows 8v to 8z).

## 4. How it is built

- **Producers.** A term computes on the device (`plot`, `surface_data`); the run path copies once
  per kept state into a `StateResult` (`analysis/steps.py`, `collect`); the registry's producer
  reads it. Element values are means over the points, as FEBio's `writeAverageElementValue`.
- **Every kept state collects every output the terms hold**, asked for or not, since the cost is
  small ([finding](../../findings/2026-11-29_output-collecting-cost.md)).
- **Unknown names** are listed by the coverage report as "not written" and the run proceeds.
- **The registry, the writers and the coverage report need only NumPy** (and h5py for VTKHDF), not
  Warp.


## 5. Decision points

All four are open; the decision is what the code does while they are.

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| O1 | Suite comparison: FEBio's plot file of the unmodified input (single precision), or a copy with log data (12 digits) | The plot file; log data on generated cases | On `co62`, `mi06`, `di03`, `sh54` every variable agreed to single precision; `co62` is a test | Steve |
| O2 | Derived variables on the device by the owning term, or on the host | Device; component order on the host | On the host they cost a quarter of the closure's run (the finding of section 4) | Warp team |
| O3 | Stream each output state to the writer, or keep all states | Keep all | The closure with every variable fits (standing measurements) | Steve |
| O4 | Outputs as objectives | Producers are kernels with `inputs` and `outputs` declared | The gap is not usefully differentiable; the smooth measures of [contact_in_run.md](contact_in_run.md) are the objectives | Warp team |

## 6. Verification

On CPU and CUDA where a model runs; tolerances in the tests: single precision for a plot file, two
separately converged solutions for log data.

| Test | What, against which FEBio files |
| --- | --- |
| `test_output_registry.py` | Types and formats; `vo_fold_with_chords` |
| `test_valve_outputs.py` | Mesh section and the closure's variables on `vo_fold_with_chords`; `truss stretch`; `co62` (needs the suite); VTKHDF |
| `test_log_data.py` | Data files, log records, formats, the command line |
| `test_output_levels.py`, `test_plot_range.py`, `test_plot_stride.py` | Section 3.0 |
| `test_surface_reaction_force.py` | `bk_surface_reaction_force` |
| `test_shell_energy.py` | Section 3.6 |
| `test_clip_outputs.py` | Section 3.7 |
| `test_element_outputs.py` | Section 3.9 |
| `test_sliding_elastic_outputs.py` | Section 3.10 |
| `test_spring_outputs_and_gradients.py`, `test_truss_force_output.py`, `test_strain_and_contact_output.py` | Springs of zero length; axial force; strain and its gradient |
| `test_febio_studio_plot_files.py` | FEBio Studio's reader |

### Standing measurements

| Setting | Value | Input | Device class | Versions | Commit | Date |
| --- | --- | --- | --- | --- | --- | --- |
| Closure outputs, `contact="febio-4.13"` | Region means and 95th percentiles of `s1`, `E1` within 0.6 % of FEBio 4.9.0's at time 0.0135; nothing "not written" (`examples/valve/mitral_closure.py`) | `P2Prolapse_Mitral.feb` | Quadro RTX 8000 | Not recorded | Not recorded | 2026-11-29 |
| Memory with every state kept (O3) | 246 states, 3.0 GB host peak; plot file 166 MB, log data 180 MB | The same, smooth contact | The same | Not recorded | Not recorded | 2026-11-29 |

## 7. Open and reserved

- **More names**, each needing a value the terms do not hold: `contact force` of other interfaces;
  `contact traction` with friction; `discrete element strain energy`; the other stress and strain
  measures; `fiber stretch`; the shell names of section 3.6; F and position on beams and springs.
- The log `contact_traction` on a solid part's facet; `Lagrange strain` of solids through
  `warp.fem`; streaming (O3); OpenUSD ([model.md](model.md)); whether to keep `"reference contact
  area"`.

## 8. Depends on

The results store and writers of [model.md](model.md), the `Term` contract of
[run_path.md](run_path.md), and the step levels of [steps.md](steps.md).
