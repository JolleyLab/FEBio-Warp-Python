# Output registry

Template for discussion, November 29, 2026 (v0.3). v0.3 has a first registry in code, with the plot variables and the log data the open mitral closure input requests. v0.2 (November 26) was design only. Nothing here is settled: decisions O1 to O4 are open, and section 5 says what was built while they are. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Scope.** How the variables a FEBio input asks for, in its plot file and its log file, are produced from a State and written. The plot file format itself is in [model.md](model.md).

## 1. Summary

- **One table says what is written.** `output/registry.py` maps FEBio's plot variable name to its dictionary section, type, storage format and producer. The plot file writer, the VTKHDF writer and the coverage report read it.
- **Twenty plot variables were written when this note was revised, 27 on December 4, 2026, 41 on December 6 and 42 on December 8**: the four beam variables, `rotation`, `nodal acceleration` and `element strain energy` came on December 4, the ten rigid body variables and `contact traction` (section 3.7) and the element `velocity`, `acceleration` and `strain energy density` (section 3.9) on December 6, `contact force` (section 3.10) on December 8. The twenty: the eight the open mitral closure input requests, `reaction forces`, ten more that a user of FEBio Studio would add to a valve model, and `surface reaction force` for the device path (since November 30, 2026). Section 3 lists them. A variable the results hold no data for is not listed in a file.
- **Log data is written as FEBio writes it** (`output/logdata.py`): `node_data`, `element_data`, `face_data`, `surface_data`, `rigid_body_data` and `rigid_connector_data`, to the files the records name or to the log file. The command line `run` writes them beside the plot file, which it did not do before (section 3.3).
- **The closure input reports no output as "not written"**, and its written files agree with FEBio's within about 1 percent in the published measures (section 6).
- **Outputs follow FEBio's definitions**, also where they surprise: the gap of a contact potential is not the smallest distance (section 3.2), and the element log names `Ux`, `Uy`, `Uz` are stretches, not displacements (section 3.3).
- **Still open**: O1 to O4, streaming to the writer, and the names in section 7.

## 2. From a State to a file

```mermaid
flowchart TB
    req["Output section of the input<br/>plot variables, log data"]
    reg["Registry<br/>FEBio name, type, producer<br/><i>output/registry.py</i>"]
    logt["Log names<br/>Ux, s1, E1, contact gap<br/><i>output/logdata.py</i>"]
    state(["State at an output time"])
    prod["Terms that own a value<br/>domain, contact term, system<br/>kernels on the device"]
    host["Results on the host<br/>one copy per output state"]
    cov["Coverage report<br/>names without a producer:<br/>not written"]
    xplt[".xplt"]
    vtk["VTKHDF"]
    log["Log file and<br/>data files"]

    req --> reg
    req --> logt
    state --> prod --> host
    reg --> cov
    logt --> cov
    host --> reg
    host --> logt
    reg --> xplt
    reg --> vtk
    logt --> log
```

## 3. What is written

### 3.0 Which states: the plot and output levels

Added December 5, 2026 (Handoff AD3). Read at `e4df3f8` in `FEBioModel::WritePlot` and `WriteData` (`FEBioLib/FEBioModel.cpp`): every event reads the level of the step that runs. `PLOT_MAJOR_ITRS` writes at each converged time step; `PLOT_MUST_POINTS` at must points, which need a time stepper (`isMustPoint` tests `m_timeController`), so a step without one writes no state, as `OUTPUT_MUST_POINTS` writes no record; `PLOT_STEP_FINAL` at `CB_STEP_SOLVED`, once per step; `PLOT_FINAL` at `CB_SOLVED`, once at the end of the run, with the last step's level. The state at time zero: with one step it is written at `CB_INIT` when the step has a time stepper, `plot_range` starts at 0 or `plot_zero_state` is 1; with several steps it is written when the first step is activated, and neither setting is read. The run (`analysis/steps.py`, `run`) selects the plot states (`Results.states`) and the log states (`Results.log_states`) by these rules, step by step; the device States a run keeps for a restart or the adjoint are every converged time step whatever the plot level (as before, except `PLOT_MUST_POINTS`, which keeps the must points only). `PLOT_MINOR_ITRS`, `PLOT_AUGMENTATIONS` and `PLOT_NEVER` stay refused. `Results.iterations` holds the Newton iterations of every converged time step whatever the levels write, and the tools that count time steps or iterations against FEBio read it (`tools/measure_newton.py`, `tools/suite_scoreboard.py`). The single-step runner (`compiled.py`, `compile`, and `analysis/static.py`, `run`), which shares the coverage report, follows the same levels; its one step's end is the run's end.

Seen with FEBio 4.13.0 at `e4df3f8` (MKL 2024.2 Pardiso, one thread; the skyline build writes the same states and records) on two static steps (`bk_levels_*`, `generate_tpvr_readers.py`), and followed here (`tests/test_output_levels.py`): `PLOT_STEP_FINAL` with `OUTPUT_FINAL`, `plot_zero_state` 0 and 1, no time stepper: plot states at 0, 1, 2 for both, one log record and one data file record at 2. Step 1 `PLOT_STEP_FINAL` and `OUTPUT_MAJOR_ITRS`, step 2 `PLOT_MAJOR_ITRS` and `OUTPUT_FINAL`, with a time stepper: plot at 0, 1, 1.25, 1.5, 1.75, 2; log at 0, 0.2, ..., 1 and 2. `PLOT_FINAL` in both steps: plot at 0 and 2. State times, record times and values equal FEBio's (plot to single precision, log to 1e-9 of the largest value). The three project 152 inputs ask for `PLOT_STEP_FINAL` and `OUTPUT_FINAL` in their three steps: four plot states (time zero and the end of each step) and one record in each of their two node data files.

### 3.1 Plot variables

Type and format are FEBio's, read from the constructor of each class in `FEBioMech/FEBioMechPlot.h` and checked against the dictionary of a FEBio 4.13.0 plot file (`tests/test_output_registry.py`).

| Plot variable | Mitral | TPVR (file 3599) | FEBio class | Type, per | Produced by |
| --- | --- | --- | --- | --- | --- |
| `displacement` | yes | yes | `FEPlotNodeDisplacement` | vector, node | The State |
| `stress` | yes | yes | `FEPlotElementStress` | symmetric tensor, element | Domain point data, mean over points |
| `reaction forces` | | yes | `FEPlotNodeReactionForces` | vector, node | The system, kept per state |
| `relative volume` | yes | yes | `FEPlotRelativeVolume` | scalar, element | Brick domain (kernel on the State) and solids through `warp.fem`: mean of det F over the points |
| `Lagrange strain` | yes | yes | `FEPlotLagrangeStrain` | symmetric tensor, element | Brick domain (hex8, penta6, tet4 since December 2, 2026, and the shells). Not for a solid through `warp.fem` (`solids="warp.fem"`): the part is left out |
| `shell thickness` | yes | yes | `FEPlotShellThickness` | scalar, element and node (`FMT_MULT`) | Brick domain: length of the current director at each node |
| `contact gap` | yes | yes | `FEPlotContactGap` | scalar, facet | Contact term: contact potential and `sliding-elastic` |
| `contact pressure` | yes | yes | `FEPlotContactPressure` | scalar, facet | As `contact gap` |
| `discrete element force` | yes | | `FEPlotDiscreteElementForce` | vector, element | Spring domain, on the discrete domains only |
| `discrete element signed force`, `stretch`, `elongation`, `percent elongation`, `length` | | | `FEPlotDiscreteElement...` | scalar, element | Spring domain. `percent elongation` is the fraction (L - L0) / L0, as in FEBio. Where a length is zero the values are FEBio's, see below |
| `discrete element direction` | | | `FEPlotDiscreteElementDirection` | vector, element | Spring domain: the unit vector from the first node to the second, and the zero vector for a spring of zero length, as in FEBio |
| `truss stretch` | | | `FEPlotTrussStretch` | scalar, element | Truss domain, on the truss parts only |
| `right stretch` | | | `FEPlotRightStretch` | symmetric tensor, element | Mean over the points of U, which the log names `Ux` to `Uxz` use too |
| `contact area` | | | `FEPlotContactArea` | scalar, surface (`FMT_REGION`) | Contact term: one number per contact surface |
| `surface reaction force` | | | `FEPlotNetSurfaceReactionForce` | vector, surface (`FMT_REGION`) | The registry, from the nodal reaction forces of the state: the sum over the nodes of the surface, each once. Written for the surface a request names (`<var type="surface reaction force" surface="name"/>`), one dictionary entry per request, as FEBio lists it. A request that names no surface is listed with no values: FEBio builds the surface from the request and otherwise writes the variable only for a surface another feature has built, which is not followed. The nodal reaction FEBio reports is zero at a fixed component, so a face held by `zero displacement` sums to zero and one held by a prescribed displacement to the load it carries (both seen in FEBio 4.13.0 runs). Against FEBio's plot file and the sums of its logged nodal reactions on `bk_surface_reaction_force` (`tests/test_surface_reaction_force.py`): 2e-6 of the largest component against the file, which is in single precision, and 1e-9 against the log |
| `nodal velocity` | | | `FEPlotNodeVelocity` | vector, node | The State; zero in a static step, as in FEBio |
| `element strain energy` | | | `FEPlotElementStrainEnergy` | scalar, element | Brick and three-field domains: the integral of the strain energy density over the reference volume of the element; 0 for `viscoelastic` and `prestrain elastic`, as FEBio (section 3.6) |
| `velocity`, `acceleration` | | | `FEPlotElementVelocity`, `FEPlotElementAcceleration` | vector, element | Brick and three-field domains (solids and shells): the mean over the points of the material point's velocity and acceleration, alpha_f v + (1 - alpha_f) v_n and alpha_m a + (1 - alpha_m) a_n. Not the nodal variables, which are `nodal velocity` and `nodal acceleration`. Left out for a rigid part, a truss, a beam and a spring, as FEBio (section 3.9) |
| `strain energy density` | | | `FEPlotStrainEnergyDensity` | scalar, element | Solid parts of the brick and three-field domains: the mean over the points of the strain energy density, the log's `sed`. Listed with no value for a shell part, as FEBio (sections 3.6 and 3.9) |

The rows without a mark are not requested by either input. They are the variables a user of FEBio Studio would add to a valve model from values the terms already hold (section 3.5).

What FEBio's plot file holds beside the values, and is followed:

- **Springs are domains.** FEBio adds one line2 domain per `<discrete>` entry after the parts, numbers its elements on from the largest element ID, lists the discrete materials among the parts and adds an element set per discrete set. The writer does the same, so the chords are in the file as FEBio Studio expects them (section 3.5).
- **`plot_range` is applied by FEBio only to a step without a time stepper** (`FEBioModel::Write`: the range is tested when `m_timeController` is null). With a time stepper every converged step is written and the initial state too, whatever the range; seen in FEBio 4.13.0, where `plot_range` 400,-1 on a run of 60 steps gives the same 86 states with a time stepper and one state, the last, without. All states are kept here, so the coverage report marks a range as without effect beside a time stepper and refuses one that FEBio would apply (`tests/test_plot_range.py`). To follow such a range the states written would have to be chosen by step number, as `plot_stride` would need.
- **A domain without a variable is left out**, not written as zeros. A rigid part has no `stress` and no `Lagrange strain` in FEBio's file (it was written as zeros here before); it has `relative volume` 1 and, as a shell part, the thickness of the input.
- **`shell thickness` at time zero is the input's thickness**, not the director length: FEBio's first update has not run. The two differ where the nodal director averages elements that meet at an angle.
- **Surface variables are written for every surface of a contact interface.** The secondary surface of a single-pass `sliding-elastic` interface holds zeros; the secondary of a contact potential holds its pressure and a gap of zero.

### 3.2 Gap, pressure and area of a contact potential

Read from `FEContactPotential.cpp` and confirmed facet by facet against FEBio 4.13.0 (`contact/gap.py`, `tests/test_valve_outputs.py`).

- **Pressure**: the magnitude of the traction at an integration point, which is the sum over the other points of the pair force per area times their integration weight.
- **Area**: the current area of the integration points whose traction is not zero, per surface.
- **Gap**: set on the primary surface only, while FEBio builds its list of active element pairs. The integration points of a primary element are taken in order. A point looks at each secondary element that no earlier point of its element has found, takes the first integration point of that element that passes the tests (within `R_out`, the normal test `w_tol`, the reference distance `R0_min`), and keeps the smallest such distance. A point that finds no new element keeps zero.

The gap is therefore not the smallest distance to the other surface. A facet whose first point finds every element in range has zero at its other points, and the facet value, the mean over the points, is near a quarter of a distance (on the small case no facet value reaches `R_out`/2). It is followed here because the variable is FEBio's and the published post-processing reads it. Whether it is intended is question 12 for the FEBio developers in [open_questions.md](open_questions.md).

With the smooth form of the law (`contact="smooth"`, or `smooth contact potential`), the same rule is applied with that form's contact points and pair tests, so the values are over the pairs that can act; they are not FEBio's facet by facet.

### 3.3 Log data

FEBio's `logfile` section, as `FEBioOutputSection::ParseLogfile` and `DataRecord::Write` have it.

| Topic | FEBio | Here |
| --- | --- | --- |
| Where rows go | With `file=`, to that file under `*Step`, `*Time`, `*Data` lines; without, to the log file under `Data Record #n` | The same, in the folder of the log file. A name that would leave that folder (an absolute path, or one with `..`) is reduced to its last part; FEBio follows it |
| Numbers | Item and values separated by `delim` (a space by default), 12 significant digits. With `format`, the format string with `%i`, `%l`, `%g` (6 digits), `%t`. A `%n` in the format prints the two characters `%s` and a line break in place of the text before it (`DataRecord::printToFormatString`) | The same, `%n` included (`output/logdata.py`); whether FEBio intends it is question 13 of [open_questions.md](open_questions.md) |
| Items | A node set, an element set (a part, a discrete set and a part list named as `@part_list:Name` are element sets), the facets of a surface from 1, one row for a surface | The same, except that with node ids that do not run from 1 to N FEBio's `node_data` file holds other nodes than the set's and this code writes the set's ([deviations.md](deviations.md), row 8m; question 37) |
| Step number | Time steps completed in the analysis step; it starts again in each step | The same (seen in a FEBio log of a two-step input) |
| When | By the `output_level` of the step that runs (`FEBioModel::WriteData`): `OUTPUT_MAJOR_ITRS` at time zero (the first step's level, `CB_INIT`) and at every converged time step; `OUTPUT_MUST_POINTS` at the time stepper's must points; `OUTPUT_FINAL` once when the whole run ends (the last step's level, `CB_SOLVED`); `output_stride` | After the run, for the states the run selected for the log by the same rules (`Results.log_states`). `OUTPUT_MINOR_ITRS` and `output_stride` other than 1 are reported as not followed |
| Log file | FEBio's log of the solution with the records in it | The records only |

The log names are FEBio's log data classes (`FEBioMech/FEBioMechData.cpp`), and three differ from what the plot names suggest:

- **`Ux`, `Uy`, `Uz` of `element_data` are components of the right stretch tensor U** (`FELogElemRightStretchX`), not displacements. They are near 1.
- **`s1` and `E1` are the mean over the integration points of the principal value at each point**, by FEBio's closed form (`mat3ds::exact_eigen`), not the principal value of the mean tensor.
- **A spring where a length is zero has FEBio's values, inf and NaN included.** FEBio guards a spring of zero current length in its stiffness only; its plot and log variables are computed from the node positions with no guard (`FEBioMechPlot.cpp`, `FEBioMechData.cpp`). So a collapsed spring is written with length 0, elongation -L0, stretch 0, percent elongation -1 and direction (0, 0, 0), and a spring between coincident nodes (rest length 0, as `Spring01` of the suite's `di01`) with a stretch and a percent elongation of inf, and NaN while its length is zero too. The plot file, the log file and the VTKHDF file carry these values, and no warning is raised. FEBio's log prints `-nan` where this code prints `nan`. Compared with FEBio 4.13.0 on `ch_spring_zero_lengths` (`tests/test_spring_outputs_and_gradients.py`). Before November 30 the length of a collapsed spring was written as 1 and its direction as (1, 1, 1), the values of the guard.
- **`discrete element force` in the log is the signed scalar force**; the plot variable of that name is the force vector. `discrete element signed force` is a plot name only. `effective stress` is the von Mises norm of the mean stress (`mat3ds::effective_norm`), not the mean of the norm.

| Record | Names written |
| --- | --- |
| `node_data` | `x`, `y`, `z`; `ux`, `uy`, `uz`; `vx`, `vy`, `vz`; `ax`, `ay`, `az`; `Rx`, `Ry`, `Rz` |
| `element_data` | `sx` to `sxz`; `s1`, `s2`, `s3`; `Ex` to `Exz`; `E1`, `E2`, `E3`; `Ux` to `Uxz`; `Fxx` to `Fzz`; `x`, `y`, `z`; `J`; `sed`, `devsed`; `effective stress`; `discrete element force`, `discrete element elongation`, `discrete element stretch` |
| `face_data` | `contact gap`, `contact pressure` |
| `surface_data` | `contact area` |

The closure asks for `Ux;Uy;Uz;s1;E1`, `contact gap` and `contact area`. The others are the names the logs stored under `references/small_problems` use, which is how the writer is checked, and those MJ asked for on November 29 (section 3.5). A record with a name that has no producer is left out whole and reported as "not written".

**Which files `run` writes, and where.** `python -m febio_warp run input.feb -o folder/name.xplt` writes `folder/name.xplt`, and, where the input has a `<logfile>` with a record that can be written, `folder/name.log` and the data files its records name with `file=`, all in `folder` (made before the run if it is missing). Without `-o` the folder is the input's. That is a changed default of the command line: before the registry it wrote the plot file only. FEBio run in the same folder writes a log of the same name, so a log that this program did not write is kept: the run goes ahead, the plot file is written, the log data is not, and a line says so. `--overwrite-log` writes it anyway, and `write_logfile(..., overwrite=True)` is the same choice for a caller. The data files carry no mark of who wrote them, so the test is on the log alone. The plot file is overwritten without a test, as it was before.

### 3.4 VTKHDF

The VTKHDF writer takes the same variables from the registry, in double precision. A VTK grid has no surfaces, and a cell array covers every cell, so: a part without a variable holds zeros; `shell thickness` is the mean over the nodes of an element; a surface value is on the element its facet belongs to; the springs of a model with discrete sets are line cells after the parts. A file holds the variables the input requests and the results hold; before the registry it held `displacement` and `stress` whatever the input asked. `contact area`, one number per surface, has no cell to be on and is not written to VTKHDF; it is in the plot file and the log data. One array is not a plot variable of FEBio and is written only on request (`--axial-force`, or `axial_force=True` of `write_vtkhdf`): `axial force`, the chord tension of the trusses, zero on every other cell (section 3.5).

### 3.5 Compatibility with FEBio Studio and the FEBio tools

The aim is that a plot file and the log data written here are read by FEBio Studio, and by scripts written for FEBio's files, with no change. Three rules keep it so:

- **Every name, type and format is FEBio's**, and a test reads them from the dictionary of a plot file FEBio wrote (`tests/test_output_registry.py`). A new variable is added with a FEBio plot file that holds it.
- **The mesh section is laid out as FEBio lays it out** (domains, parts, element sets, springs as domains), compared with FEBio's file entry by entry.
- **No name of our own goes in a FEBio file.** A quantity FEBio does not have (the chord tension of a truss, `axial_force`) is not written under an invented plot or log name. It is written on request to files that are this package's own: with `--axial-force`, a cell array `axial force` of the VTKHDF file (`axial_force=True` of `write_vtkhdf`) and a data file per truss part (`write_axial_force`) in the layout of FEBio's data files (`output/truss_force.py`). From FEBio's own files it follows as N = s A lambda^(-2v), with s the axial `stress`, lambda the `truss stretch`, A the area of the input and v the material's Poisson's ratio (`axial_force_from_febio`; checked against FEBio 4.13.0's plot file of `ch_truss_chords`, `tests/test_truss_force_output.py`).

Beyond what the two valve inputs request, the registry holds the variables a user would add in FEBio Studio for a valve model and that the terms already hold: the other spring variables, `truss stretch`, `right stretch`, `contact area` and `nodal velocity`.

Not done: no file written here has been opened in FEBio Studio itself. The check so far is the reader of this package on both files. Opening the closure's plot file in FEBio Studio is a step for a person with the program.

### 3.6 Shell outputs: what FEBio writes and what is written here

December 4, 2026, step 4 of the order in [patch_planning.md](patch_planning.md) (patch_planning.md P2). Read from FEBio's source at `e4df3f8` (4.13.0): the plot classes registered in `FEBioMech/FEBioMechModule.cpp`, their `Save` in `FEBioMech/FEBioMechPlot.cpp`, and the log classes in `FEBioMech/FEBioMechData.cpp`. Both shell domains FEBio-Warp follows, `elastic-shell` (`FEElasticShellDomain`) and `three-field-shell` (`FE3FieldElasticShellDomain`, derived from it), are `FESSIShellDomain`s, and a tri3 and a quad4 shell use FEBio's `FE_SHELL_TRI3G6` and `FE_SHELL_QUAD4G8` rules, two points through the thickness. Nothing in this table has been run against FEBio yet; it is a reading of the source.

| Name | Kind | What FEBio writes for these shells | Here |
| --- | --- | --- | --- |
| `stress` | plot, element | Mean over the points of the Cauchy stress | yes |
| `Lagrange strain` | plot, element | Mean over the points of E | yes |
| `relative volume` | plot, element | Mean over the points of J | yes |
| `shell thickness` | plot, element and node | Length of the current director at each node | yes |
| `sx` ... `sxz`, `s1` ... `s3`, `Ex` ... `E3`, `Ux` ... `U3`, `J`, `effective stress` | log, element | As for a solid: means over the points, all points of the shell | yes |
| `shell strain` | plot, element | Mean over the points of E, the same numbers as `Lagrange strain` for these domains (the EAS and ANS domains write their own strain `m_E`) | no |
| `shell relative volume` | plot, element | Mean over the points of J, the same as `relative volume`; marked deprecated in the source | no |
| `shell director` | plot, element and node (`FMT_MULT`) | At each node of each element, the reference director (nodal `m_d0` with `shell_normal_nodal`, else the element's `m_d0[j]`) plus the displacement less the shell displacement, `d0 + u - s` | no |
| `nodal shell director` | plot, node | The current director `FENode::m_dt`, zero at a node without a shell | no |
| `shell displacement` | plot, node | The shell displacement degrees of freedom `sx`, `sy`, `sz` | no |
| `shell top stress`, `shell bottom stress` | plot, element | Stress extrapolated linearly from the two points through the thickness to the face (`writeShellElementValues`), then the mean over the points of the mid-surface | no |
| `shell top strain`, `shell bottom strain` | plot, element | As above with E | no |
| `shell top nodal stress`, `shell bottom nodal stress`, `shell top nodal strain`, `shell bottom nodal strain` | plot, element and node | The face values above projected to the nodes (`writeShellNodalProjectedElementValues`) | no |
| `element strain energy` | plot, element | Sum over the points of W detJ0 w, the integral over the reference volume (`_writeIntegratedElementValueT`, `FESSIShellDomain.cpp`) | yes, since December 4, 2026 |
| `current element strain energy` | plot, element | Integral of the material point's `m_Wt`, which FEBio sets only in a step at alpha_f = 1/2, so 0 in a static step (seen in FEBio 4.13.0) | no: not the same integral; it would need the midpoint rule's stored energy |
| `sed` | log, element | Mean over the points of `StrainEnergyDensity`; 0 for a rigid material | yes, since December 4, 2026 |
| `devsed` | log, element | As `sed` with the deviatoric energy of an uncoupled material; 0 for any other | yes, since December 4, 2026 |
| `strain energy density`, `deviatoric strain energy density`, `specific strain energy` | plot, element | **Not written for a shell**: `Save` returns false for a domain that is not solid. FEBio lists the variable in the dictionary and writes no value for the shell part (seen in FEBio 4.13.0) | `strain energy density` since December 6, 2026: listed, with values for the solid parts and none for a shell part, as FEBio (section 3.9); the other two not built |

Two details matter for the energy outputs. FEBio's `StrainEnergyDensity` is 0 for `viscoelastic` (overridden to return 0 in `FEViscoElasticMaterial.h`; the full form in the `.cpp` is commented out) and for `prestrain elastic` (`FEPrestrainElastic` does not override the base, which returns 0), so `sed` and `element strain energy` are 0 for both. And the strain energy measure the patch work needs for a shell is the log's `sed` or the plot's `element strain energy`, not the plot's `strain energy density`, which FEBio does not write for shells.

**Built, December 4, 2026** (MJ's choice, from the list above: the energy outputs now; the director, shell displacement, shell strain and the face values wait for the EAS and ANS work). One kernel of the brick domain, which the three-field domain inherits (`elements/brick_domain.py`, `_make_energy_kernels`), gives at every integration point W, W_dev and W detJ0 w at the deformation of `State.domain_u`, from the material's energy function: the energy of a coupled material; for an uncoupled one on `three-field-shell`, W_dev from its energy and W = W_dev + U(J) with J = det F of the point, as `FEUncoupledMaterial::StrainEnergyDensity` (not the element's dilatation). For `viscoelastic` and `prestrain elastic` all three are 0, FEBio's value, although this code defines an energy for `prestrain elastic` (`materials/prestrain.py`): a nonzero prestrain energy is past FEBio and would need its own name and a row in beyond_febio.md (X5 of patch_planning.md). Not produced, so the part is left out of the plot file and logs 0, where the material is `uncoupled prestrain elastic` (FEBio's sed there is U(J) alone; no case runs it), a mixture that holds a prestrain or viscoelastic material, or a material without an energy; nor for parts not on the brick domain (solids through `warp.fem`, beams, trusses, springs). The launches declare their inputs and outputs, so an objective built on `element strain energy` is on the tape through the displacement and the material parameters. The kernel serves the solid parts of the brick domain too (hex8, penta6, tet4), whose values have not been compared with FEBio.

Every FEBio material this code reads defines its energy in FEBio (`StrainEnergyDensity`, or `DevStrainEnergyDensity` for an uncoupled one; read at `e4df3f8`), except the three named above. Whether FEBio's value equals this code's energy function was checked for `isotropic elastic`, neo-Hookean and Mooney-Rivlin only, by the cases below.

Compared with FEBio 4.13.0 (`tests/test_shell_energy.py`, the `en_` cases of `references/small_problems`, FEBio's plot file kept with each). The largest difference over every state and element, relative to the largest FEBio value of the case; the log has 12 digits, the plot file is single precision:

| Case | `sed` | `devsed` | `element strain energy` |
| --- | --- | --- | --- |
| tri3 and quad4, biaxial stretch 1.05, `isotropic elastic` | 8e-13 | 0 (FEBio 0) | 2e-8 |
| tri3 and quad4, biaxial stretch 1.05, neo-Hookean | 1.3e-12 | 0 (FEBio 0) | 2e-8 |
| tri3 and quad4, biaxial stretch 1.05, Mooney-Rivlin, `three-field-shell` | 1e-12 | 5e-13 | 3e-8 |
| quad4, `viscoelastic` and `prestrain elastic` | 0 (FEBio 0) | 0 | 0 |
| tri3, one element, pressure 5e-4, neo-Hookean | 7e-10 | 0 | 3e-8 |
| quad4, one element, pressure 5e-4, neo-Hookean | 1.4e-10 | 0 | 3e-8 |
| the 18 tri3 of `sh_tri3_patch`, Mooney-Rivlin, `three-field-shell`, pressure 0.3 | 6e-13 | 1.4e-12 | 4.5e-8 |

The same from the plot file and log this code writes. FEBio itself agrees with the closed form of the biaxial cases (W of the material at F = diag(s, s, s_z) with sigma_zz = 0, and W times the reference volume): `sed` to 2e-12, `element strain energy` to 3e-8, `devsed` to 1.5e-9 (W_dev is not stationary in the thickness stretch, so it shows where Newton stopped). Gradient of the sum of the element strain energies, through the equilibrium (`solve_on_tape`) and the energy kernel, against central differences of whole runs, with respect to E of neo-Hookean and the pressure on the quad4 element, and c1 of Mooney-Rivlin and the pressure on the sheet: within 1e-5 relative.

The planner's membrane strain energy and FEBio's shell energy, which includes bending, agree only where bending is negligible.

Not listed: the general element variables that are not shell-specific (`PK2 stress`, `PK1 stress`, `infinitesimal strain`, `Almansi strain`, `deformation gradient`, the Cauchy-Green and left stretch tensors, the log's `Sxx`, `Pxx`, `Hx`, `Vx`, `ex` families and others; `Fxx` is written since December 6, 2026, section 3.9). Some apply to shells; which do was not read here. Seventeen shell-related names above, in twelve rows, were missing on December 4, more than this step was to build without a choice; MJ chose the energy outputs (below).

### 3.7 The outputs of the clip: rigid bodies, connectors, contact traction

December 6, 2026, Handoff AG, piece AG1. Read from FEBio develop at `a2a2bda` (`FEBioMech/FEBioMechPlot.cpp`, `FEBioMech/FERigidBody.cpp`, `FEBioMech/FEBioMechData.cpp`, `FECore/FEMesh.cpp`) and checked against that build's files (`references/small_problems/febio_dev/`, cases `ou_*`, made by `generate_clip_outputs.py`; `tests/test_clip_outputs.py`).

| Name | Kind | What FEBio writes | Here |
| --- | --- | --- | --- |
| `rigid position`, `rigid velocity`, `rigid acceleration` | plot, domain, region | The center of mass of the body of the part's material and its Newmark velocity and acceleration | yes |
| `rigid angular position`, `rigid rotation vector` | plot, domain, region | Both the rotation vector of the body's rotation | yes |
| `rigid angular velocity`, `rigid angular acceleration`, `Euler angle` | plot, domain, region | As stored on the body; the Euler angles unwrapped from the last state (`FERigidBody::SetRotation`) | yes |
| `rigid force`, `rigid torque` | plot, domain, region | The reaction on the body (`m_Fr`, `m_Mr`); for a body the input moves, minus the forces assembled on its nodes, and the moment about its center | yes |
| `rigid_body_data` | log | The 40 names `x` ... `EulerZ` of the bodies of the material IDs given (all rigid materials without items) | yes |
| `rigid_connector_data` | log | The 12 names `RCFx` ... `RCthz`; the items are places among FEBio's nonlinear constraints | yes; refused for a model with a Constraints section, whose numbers would not be FEBio's |
| `contact traction` | plot, surface | The traction of the interface at the facet's points, averaged | yes for `contact potential`, `sticky`, frictionless `sliding-elastic` (between two moving surfaces, and since December 8 against a fixed target in both forms, section 3.10); `tied-elastic` written, not compared; `sliding-elastic` with friction not written |
| `contact_traction` | log, face | Not the plot variable: the stress of the solid element under the facet times the normal (`FEContactSurface::GetSurfaceTraction`), so zero on a shell or rigid facet | zero on those, as FEBio; refused on a facet of a solid part |

What FEBio does that is followed:

- **Velocity and acceleration of every body in every step** by Newmark's update, with beta 1/4 and gamma 1/2 in a static step, so a static run logs nonzero rigid velocities.
- **A connector before it is active** logs zero force and its measured gap; after it is switched off, the last force it had.
- **The contact potential's force is not in the reaction of a moved body** (its load vector skips rigid nodes; question 31 of [open_questions.md](open_questions.md)). The reaction of `ou_strip_moved_block` is therefore zero in both codes.
- **A surface name finds the first surface of that name** in reading order (`FEMesh::FindSurface`): the Boundary, Loads and Contact sections of the model, then of each step. A surface a surface load named first has no contact values, even where a later interface acts on a surface of the same name. This held for `contact pressure` too, which before this change was overwritten by the last interface on the surface.
- **The state at time zero** has no values for the interfaces of a step, the first included: FEBio writes it before the step activates them.

Measured against FEBio develop, on CPU and a Quadro RTX 8000:

| Case | What it covers | Log | Plot |
| --- | --- | --- | --- |
| `ou_rigid_lock` | two bodies with unknowns, static, a lock from step 2 | 6e-7 of a column's largest value (the forces of the augmented Lagrangian lock) | single precision |
| `ou_strip_moved_block` | a body the input moves, a contact potential | 2e-10 | single precision |
| `ou_clip_a` | the mini clip, dynamic, two revolute joints | 2e-8 | single precision; the same surfaces in every state |
| `mc_clip_d` with these outputs (not stored, 0.5 MB plot file) | every stage of the mini clip, sticky grasp, locks | 4.3e-9 | single precision; rigid torque 4.6e-8 |

Not verified: the reaction of a moved body under sticky or sliding contact, and the `contact traction` of `tied-elastic`. The count of grasped nodes is in `results.contact[interface]["attached nodes"]`; FEBio's files have no name for it, so none is written.

### 3.8 A run that fails

FEBio writes each state to the plot file as it converges, so a failed run leaves the states before the failure. Here the states are collected in memory: on any exit that is not a normal end (a `SolveError`, an interrupt, a termination signal, any other error) the run attaches them to the exception (`err.results`) with the last converged State (`err.state`), and the command line writes the plot file and the log data from them and the State beside them as `<output stem>.failed.npz`, says in one line what it wrote, and raises the exception ([run_path.md](run_path.md), section 3, "What a run hands back"). Not written then: the VTKHDF file and the axial force files. `tests/test_run_path.py`, `FailedRun`; `tests/test_run_handback.py`, `CommandLine`.

### 3.9 Outputs of the material points: F, position, velocity, acceleration, strain energy density

December 6, 2026 (Handoff AG, piece AG1: 1a, 1b, 1g, 1h). Read in FEBio develop at `a2a2bda`: the log classes `FELogElemDeformationGradientXX` to `ZZ`, `FELogElemPosX` to `Z` and `FELogNodeXAcc` to `ZAcc` (`FEBioMech/FEBioMechData.cpp`), the plot classes `FEPlotElementVelocity`, `FEPlotElementAcceleration` and `FEPlotStrainEnergyDensity` (`FEBioMech/FEBioMechPlot.cpp`), and where the material point values are set: `UpdateElementStress` of `FEElasticSolidDomain`, `FEElasticShellDomain`, `FE3FieldElasticSolidDomain`, and `FEDomain::CreateMaterialPointData`.

| Name | Kind | FEBio | Here |
| --- | --- | --- | --- |
| `Fxx`, `Fxy`, ..., `Fzz` | log, element | The mean over the points of `m_F`. **At alpha_f below 1, `m_F` is alpha_f F_t + (1 - alpha_f) F_p**, the deformation the stress is evaluated at, not that of the end of the time step; on a shell the mean is over all points, through the thickness too | The same: a kernel of the brick domain (`deformation_gradient`) at `State.domain_u`, the mean taken on the device |
| `x`, `y`, `z` | log, element | The mean over the points of `m_rt`, the position of the point at the same configuration (alpha_f x + (1 - alpha_f) x_n) | The same, by the shape functions at the points (`point_values`) |
| `velocity`, `acceleration` | plot, element | The mean over the points of `m_v` and `m_a`: in a dynamic step alpha_f v + (1 - alpha_f) v_n and alpha_m a + (1 - alpha_m) a_n (so 2 a - a_n with `rhoi` 0). Set only in a dynamic step (`m_update_dynamic`), so zero in a static step and kept from the last dynamic update in a static step after one; but the three-field solid sets them in every step, from the nodal values FEBio's predictor leaves in a static step. `Save` returns false for a rigid part, a truss, a beam and a spring | The same (`State.domain_v`, `State.a_mass`; `State.v_material` and `State.a_material` in a static step after a dynamic one; `Term.static_velocity_update` for the three-field solid) |
| `ax`, `ay`, `az` | log, node | `FENode::m_at` | The State's acceleration, as `nodal acceleration`: zero in a static step, the predictor's value in a static step after a dynamic one |
| `strain energy density` | plot, element | The mean over the points of `StrainEnergyDensity`, for a domain of class `FE_DOMAIN_SOLID` with an elastic material: no value for a shell or a rigid part | The same numbers as the log's `sed`, for the solid parts |

Three things FEBio does that are followed:

- **A rigid part's material points are never updated** (`FERigidSolidDomain::Update` does nothing): its `Fxx` to `Fzz` are those of the identity and its `x`, `y`, `z` the reference position of the element (the shape functions at the points times the reference nodes, whose mean over FEBio's rules is the mean of the nodes), while the body moves.
- **At time zero no update has run**: F is the identity, velocity and acceleration are zero (the initial acceleration of a dynamic step is on the nodes, not the points), and the position is that of `CreateMaterialPointData`, which for a shell is the mean of its nodes and not of the points through the thickness (those are half the thickness away when the nodes are on the front face).
- **`velocity` and `acceleration` of the plot file are element variables.** The nodal ones are `nodal velocity` and `nodal acceleration`.

- **A linear truss never sets `m_F` or `m_J`** (`FELinearTrussDomain::Update` sets `m_rt`, `m_v`, `m_a`, the stretch and the stress): its `Fxx` to `Fzz` are those of the identity and its `J` is 1 in the log, while its `x`, `y`, `z` are the middle of its ends at alpha_f x + (1 - alpha_f) x_n. The plot's `relative volume` has no truss domain. Followed; the four project 153 inputs log `Fxx` ... `J` over all elements, chordae included (`oe_truss_chords_rhoi05`).

Not built: `Fxx` to `Fzz` and `x`, `y`, `z` for a beam or a spring (FEBio has values there): a record that asks for them on such an element is not written, and the coverage report says so. Solids through `warp.fem` (`solids="warp.fem"`, a choice of the caller) have none of these outputs: the plot leaves the part out and the log writes 0.

Compared with FEBio develop (a2a2bda, MKL Pardiso, 8 threads; `tests/test_element_outputs.py`, the `oe_` cases of `references/small_problems`, `generate_element_outputs.py`, with FEBio's plot file kept with each). The largest difference over every state, relative to the largest FEBio value of the column (log) or variable (plot), CPU and CUDA alike:

| Case | `Fxx` ... | `x`, `y`, `z` | `ax` ... | `velocity`, `acceleration` | `strain energy density` |
| --- | --- | --- | --- | --- | --- |
| `oe_block_rhoi05`: one hex8, dynamic, alpha_f 2/3 | 1e-12 or less | 1e-12 or less | 6e-12 | equal (single precision) | equal |
| `oe_block_midpoint`: the same at alpha_f = alpha_m = 1/2 | 1e-12 or less | 1e-12 or less | 1e-9 | equal | equal |
| `oe_shell_dynamic_static`: 36 quad4 shells, dynamic at alpha_f 2/3, then static | 1.8e-9 | 1.2e-9 | 1e-11 | equal | no value, as FEBio |
| `oe_three_field_dynamic_static`: one three-field hex8, dynamic, then static | 4.5e-9 | 4.5e-9 | 1e-12 | equal | 3e-7 |
| `oe_strip_rigid_block`: a quad4 shell strip, static, and a moved rigid hex8 block | 5e-12 | 4e-15 | 0 | zero in both; none for the block | no value, as FEBio |
| `oe_truss_chords_rhoi05`: a damped hex8 block held by four linear trusses, alpha_f 2/3 (F identity and J 1 on the trusses) | 9.7e-12 | 1.9e-11 | 9.5e-9 | equal | 4.4e-10 |
| Suite `dy10`, one hex8, `rhoi` 1 (plot file of the unmodified input) | | | | 4e-14 | equal |
| Suite `dy14`, one quad4 shell, `rhoi` 1 | | | | 1.1e-10 | no value, as FEBio |

The three-field block's static step converges linearly in both codes (FEBio's damping stiffness), so both stop at `dtol` and its displacements differ by 2e-7. The suite has no input in the solid module that logs `Fxx`, `x`, `y`, `z` of an element or `ax`; `dy10` to `dy15` and other inputs request `strain energy density` (and `dy10` to `dy15` `velocity` and `acceleration`), of which `dy10` and `dy14` run here (`dy12` and `dy15` need the dynamic three-field terms of a material or a shell not built, `bf01` a load not built).

Gradients. F and the positions at the points are kernels on the State with their inputs and outputs declared, as the strain is, so an objective can be built on them on a tape; the velocity and acceleration at the points are the same interpolation kernel on `State.domain_v` and `State.a_mass`. No gradient test covers them yet. The run path takes their means for output only, on the device.

### 3.10 Contact force, and the nodal force of a term

December 8, 2026 (handoff AM, part AM4). Read in FEBio at `e4df3f8`: `FEPlotContactForce`, `FEPlotContactPressure`, `FEPlotContactTraction` (`FEBioMech/FEBioMechPlot.cpp`) and `FESlidingElasticSurface::GetContactForce`, `GetContactTraction`, `FESlidingElasticInterface::LoadVector` and `UpdateContactPressures`.

| Name | Kind | What it is | Built for |
| --- | --- | --- | --- |
| `contact force` | plot, surface, region (`PLT_VEC3F`, `FMT_REGION`) | One vector per surface of an active interface, `GetContactForce`. For `sliding-elastic` `m_Ft`, which `LoadVector` zeroes and then sums: on the primary surface the force at its nodes, the sum over the points with `pn` not zero of `t J w`; on the secondary the force at its nodes, minus that in one pass. Not a nodal field; FEBio writes no nodal contact force | `sliding-elastic` against a fixed target, penalty and augmented (`contact/sliding_elastic.py`). Other interfaces do not give it yet, so the variable has no data on their surfaces |
| `contact pressure` | plot, surface, item | The mean over the facet's points of `m_Ln`, which `UpdateContactPressures` sets to `Lm + eps g` (the multiplier in it) in every update | as before; with the multiplier since December 7 |
| `contact traction` | plot, surface, item | The mean over the facet's points of `m_tr`, set with `m_Ln`: `-nu Ln` in the slip branch, the only one without friction | as the row of section 3.7 |

After the last augmentation of a time step FEBio does not update again: the three variables hold the values of the last residual, with the multipliers from before the augmentation (`m_Ft` from the last `LoadVector`, `m_Ln` and `m_tr` from the last update). `SlidingElasticAugmented.surface_data` keeps those. At time zero FEBio writes zero force, pressure and traction (`m_Ft` is zero until `LoadVector` runs, and the penalty's load curve is zero there in these inputs), and the gap of the undeformed model.

**The nodal force of a term.** `Term.nodal_force(state)` (assembly/system.py) gives the force a term applies at the nodes, by entry of the field table, in the residual's sign: by default the term's residual into zeros after an update at `state`. A term whose last residual differs from an evaluation now overrides it: `SlidingElasticAugmented` after an augmentation gives the force of the last residual, with the multipliers from before it, which is the force in equilibrium at the converged iterate. Its sum over the primary surface is `contact force`, to round-off. It is what the private package's `recover.enforcement_force` computes through the residual; FEBio has no such output.

Compared with FEBio's plot files of `se_plot_patch_to_target` (penalty) and `se_al_plot_patch_to_target` (augmented), the two inputs of section 7 of [shape_enforcement.md](shape_enforcement.md) with the four contact variables, from the build with MKL Pardiso at `e4df3f8`, at every state. The penalty form agrees to single precision (largest difference 2e-8 of the largest value, the contact force the same single-precision numbers); the augmented form within 3e-7, the agreement of the run itself (the iterates differ, decision F2 of shape_enforcement.md). `tests/test_sliding_elastic_outputs.py`, CPU and CUDA.

## 4. How it is built

| Topic | Proposed in v0.2 | Built |
| --- | --- | --- |
| Registry | A table from FEBio's name to a producer, with the data class the writer needs | `output/registry.py`: name, FEBio class, dictionary section, type, format, producer. No change to how terms enter the system |
| Producers | Each term offers the variables it owns through one call | A term computes on the device (`plot`, `surface_data`); the run path copies once per output state into the results; the registry's producer reads the results. The new device code is kernels on the State (relative volume, shell thickness) or over the contact points (gap, pressure) |
| Cost of collecting | Not a concern in FEBio, which writes from the material points | Every kept state collects every output the terms hold, asked for or not, since the cost is small: 1.4 s more than before the registry on the closure (section 6). If a later variable is costly, it is to be computed only when the input or the caller asks |
| Element values from point values | FEBio's rule for each variable | The mean over the integration points, as FEBio's `writeAverageElementValue` |
| Log data | The same producers, with FEBio's log names mapped to components and principal values | `output/logdata.py`. Principal stresses and the right stretch are kernels of the brick domain; for solids through `warp.fem` the principal stresses are taken on the host |
| Timing | Producers run at output steps; one copy per variable | As proposed, for every state kept |
| Memory | Results streamed to the writer per output step | Not built. Every state is kept (decision O3); the closure with all variables fits (section 6) |
| Unknown names | Listed by the coverage report; the run proceeds | As proposed, for plot variables and for log records |

**Alternative considered.** Compute every derived variable on the host from displacement and stress after the run. It cannot give contact or spring variables, and it repeats kinematics the domains already have.

## 5. Decision points

All four are open. "Built as" is what the code does while they are.

| ID | Decision | Options | Proposed | Built as, and what was measured | For |
| --- | --- | --- | --- | --- | --- |
| O1 | How suite problems are compared. Of 374 suite inputs in the solid module, one requests log data | (a) Read FEBio's plot file from a pinned build run on the unmodified input (single precision). (b) Run FEBio on a copy with a log section added (12 digits) | (a) first; (b) where 1e-7 is not enough | (a). On `co62`, `mi06`, `di03` and `sh54`, every plot variable written here agreed with FEBio's file to the last digit of single precision or within 4e-7 relative, so single precision was enough to tell a right producer from a wrong one. The suite stores no plot file: `co62` is kept as a test with FEBio's values typed in. Log data (b) was used on generated small cases, not on suite inputs | Steve |
| O2 | Where derived variables are computed | (a) On the device by the term that owns them. (b) On the host after the run | (a) | (a) for what needs the State or the contact points. For the brick domain the element mean, the principal stresses and the right stretch are taken on the device too (they cost a quarter of the closure's run on the host); the order of components is set on the host | Warp team |
| O3 | Results in memory | (a) Stream each output step to the writer. (b) Keep all states | (a) for output | (b). The closure with all variables keeps 246 states; the process peaked at 3.0 GB of host memory (run and writing, 132 s in all), and the written files are 166 MB (plot) and 180 MB (log data) | Steve |
| O4 | Outputs as objectives | An output used in a gradient must be a kernel on the State | Producers are kernels with `inputs` and `outputs` declared | The new domain producers are such kernels. The gap of a contact potential is a kernel but not differentiable in a useful way (a minimum over a selection); the smooth contact measures of [contact_in_run.md](contact_in_run.md) are the objectives | Warp team |

## 6. Verification

| What | Against | Measured | Test |
| --- | --- | --- | --- |
| Types and formats of the registry | Dictionary of FEBio 4.13.0's plot file | Equal | `test_output_registry.py` |
| Mesh section with springs | FEBio's plot file of `vo_fold_with_chords` | Equal (domains, parts, element sets) | `test_valve_outputs.py` |
| The plot variables, but `truss stretch` | The same file, facet by facet and element by element, 31 states | Equal after rounding to single precision; compared at 1e-6 of the largest value | `test_valve_outputs.py` |
| Gap and pressure of `sliding-elastic` in the plot file | FEBio's log of `se_patch_to_target` | 1e-10 relative | `test_valve_outputs.py` |
| Suite `co62` (two hex8 blocks): relative volume, contact pressure, contact gap | FEBio's plot file of the unmodified input | 4e-7 relative or better | `test_valve_outputs.py` (needs the suite) |
| `truss stretch` | FEBio's plot file of `ch_truss_chords` | Equal after rounding to single precision | `test_valve_outputs.py` |
| `nodal velocity` | The same file as the other variables, a static case | Zero in both. The values of a dynamic step are checked through the log names `vx`, `vy`, `vz` on `bk_mass_damping`, which read the same array; no stored FEBio plot file holds a nonzero velocity | `test_valve_outputs.py`, `test_log_data.py` |
| J of a tet4 part | Closed form | Round-off | `test_valve_outputs.py` |
| Log data files and log records | FEBio's files and log of `vo_fold_with_chords` | 3e-8 of the largest value of a column or better; headings and item numbers equal | `test_log_data.py` |
| Log records of other small cases (trusses, `sliding-elastic`, two steps, dynamic) | The stored FEBio logs | 1.2e-7 or better | `test_log_data.py` |
| Plot and output levels per step | FEBio's plot files, logs and data files of the four `bk_levels_*` cases | State and record times equal; values 1e-9 (log), single precision (plot) | `test_output_levels.py` |
| VTKHDF | Read back with `vtkHDFReader` | Equal to the results | `test_valve_outputs.py` |
| Rigid body and connector data, `contact traction` | FEBio develop's files of `ou_rigid_lock`, `ou_strip_moved_block`, `ou_clip_a` | Log 6e-7 of a column's largest value or better; plot single precision (section 3.7) | `test_clip_outputs.py` |
| `contact force`, `contact pressure`, `contact traction`, `contact gap` of `sliding-elastic` against a fixed target, penalty and augmented; the sum of `Term.nodal_force` | FEBio's plot files of `se_plot_patch_to_target` and `se_al_plot_patch_to_target` (MKL Pardiso, `e4df3f8`) | Penalty: single precision (2e-8 of the largest value). Augmented: 3e-7. The sum of the nodal force equals `contact force` to 1e-12 | `test_sliding_elastic_outputs.py` |
| `Fxx` to `Fzz`, `x`, `y`, `z` of element_data; `ax`, `ay`, `az`; `velocity`, `acceleration`, `strain energy density` | FEBio develop's logs and plot files of the five `oe_` cases, and its plot files of suite `dy10` and `dy14` | Section 3.9 | `test_element_outputs.py` |

All on CPU and on CUDA. `vo_fold_with_chords` is a new small case: the folded shell strip of `sh_self_contact_fold` with three springs in two discrete sets and the Output section of the closure input. Its reference is FEBio 4.13.0 (source build at `e4df3f8`, no MKL): the log records, the plot file and the data files. Tolerances are those of single precision (plot) and of two Newton solutions converged separately (log), not of round-off.

**The closure.** `P2Prolapse_Mitral.feb` on one Quadro RTX 8000 with the `cudss` solve and the default (smooth) contact form: 245 steps, and `inspect` lists no output as "not written". The run takes 79 s, of which 9.0 s is collecting the outputs of the 246 states; on `main`, before the registry, the same run takes 78 s with 7.6 s of collecting. (As first built the collecting took 43 s of a 112 s run: the right stretch was a host eigenvalue problem per integration point. It and the principal stresses are kernels now, and element means are taken on the device before the copy.) Writing the files adds about 25 s, measured before that change. `examples/valve/mitral_closure.py` writes the plot file and the nine log data files and compares them with the files FEBio 4.9.0 wrote, which end at time 0.0135 where FEBio's run stops. At that time, here against FEBio:

| Region | `s1` mean (kPa) | `s1` 95th percentile | `E1` mean | `E1` 95th percentile |
| --- | --- | --- | --- | --- |
| A1 | 446.6 / 448.3 | 641.3 / 643.5 | 0.2926 / 0.2934 | 0.3515 / 0.3524 |
| A2 | 569.1 / 570.2 | 608.6 / 610.2 | 0.2729 / 0.2735 | 0.3030 / 0.3044 |
| A3 | 340.4 / 339.4 | 561.3 / 560.5 | 0.2623 / 0.2619 | 0.3414 / 0.3412 |
| P1 | 147.4 / 145.5 | 237.7 / 235.3 | 0.2029 / 0.2018 | 0.2630 / 0.2625 |
| P2 | 330.3 / 331.2 | 374.0 / 373.5 | 0.1902 / 0.1907 | 0.2281 / 0.2280 |
| P3 | 127.6 / 127.5 | 203.7 / 203.8 | 0.1940 / 0.1940 | 0.2297 / 0.2294 |

Contact starts at time 0.00304 in both. The contact area at time 0.0135 is 82.4 here against FEBio's 89.7. The smooth form is not FEBio's contact model (other contact points, no pairs between nearby points of one leaflet), so its area is not expected to be FEBio's.

With FEBio's form of the contact potential (`contact="febio"`, now `"febio-4.13"`, 286 steps) the same measures are closer: every mean and 95th percentile of `s1` and `E1` is within 0.6 percent of FEBio's (the largest difference is the 95th percentile of `s1` in P1, 236.7 against 235.3), and the root mean square difference of `s1` over all elements, relative to the root mean square value, has a median of 0.14 percent over FEBio's 394 output times. The contact area at time 0.0135 is 93.9 against FEBio's 89.7, 4.7 percent more.

**A correction to an earlier number.** [contact_in_run.md](contact_in_run.md) reports 90.2 against 89.7 for that area. That value summed the reference areas of the points in contact. FEBio sums current areas (`FEContactPotentialSurface::GetContactArea`), which the small case confirms to 12 digits, and the leaflets are stretched at closure, so the earlier agreement was closer than the like-for-like one. The 4.7 percent is the difference to explain; the points in contact differ between the two codes, and the normal test `w_tol`, applied per point pair here and per element pair in FEBio (decision K3), is the first thing to check. It has not been checked.

## 7. Open and reserved

- **More names.** Not written, and each needs a value the terms do not hold yet: `contact force` of interfaces other than `sliding-elastic` against a fixed target (section 3.10; between two moving surfaces it needs the sum of both passes); `contact traction` of `sliding-elastic` with friction; `discrete element strain energy`; the other stress and strain measures of the log (`Sx`, `Pxx`, `hx`); `fiber stretch`. (`ax`, `ay`, `az`, `strain energy density`, `sed` and `Fxx` to `Fzz` are written since; section 3.9.) A name that is not written is reported by `inspect`, and the run proceeds.
- **A file has not been opened in FEBio Studio** (section 3.5).
- **`Lagrange strain` of solids through `warp.fem`** (`solids="warp.fem"`). On the default route a tet4 part has it since December 2, 2026 (against the closed form of one deformation gradient per element, `tests/test_tet4_dedicated.py`; not against a FEBio plot file).
- **Streaming** results to the writer (O3).
- Variables of sticky contact; the record kinds other than the six of section 3.3. The log `contact_traction` on a facet of a solid part (section 3.7).
- Output to OpenUSD, which the model note mentions.
- **The shell outputs FEBio writes that are missing here** (section 3.6): fourteen names after `sed`, `devsed` and `element strain energy`. The director, shell displacement, shell strain and the values on the faces wait for the EAS and ANS work (MJ, December 4, 2026); `current element strain energy` is not built.
- Two areas are kept. `results.surface[surface]["contact area"]` is FEBio's (current areas, per surface) and is the one written. `results.contact[interface]["reference contact area"]` sums reference areas over both surfaces; it is the limit of the soft contact area of `contact/objectives.py` and the value `tests/test_valve_closure.py` pins. It had the name `contact area` until November 29. Whether to keep it is open.

## 8. Depends on

The results store and writers of [model.md](model.md), and the `Term` contract of the run path.
