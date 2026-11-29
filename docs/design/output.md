# Output registry

First template for discussion, November 26, 2026 (v0.2). Design only: there is no code for this note. Nothing here is settled. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Status, November 28, 2026.** The registry is still design only. The templates written since keep further values in the results that the registry would name: nodal velocity in a dynamic step; for springs, FEBio's `discrete element force` and `discrete element signed force` by discrete set; for trusses, `truss stretch` and the axial force (not a FEBio variable); as a kernel output, the chord force on a node set ([trusses_and_springs.md](trusses_and_springs.md)); and, per interface and state, FEBio's contact area, the number of pairs, the contact energy and the number of intersecting facet pairs ([contact_in_run.md](contact_in_run.md)). None of these is written as a plot variable yet. What the open valve inputs request and do not get is listed in [valve_workflow.md](valve_workflow.md).

**Status, November 29, 2026.** The registry is still design only. Two outputs were added outside it with shape enforcement ([shape_enforcement.md](shape_enforcement.md)). `Lagrange strain` is produced for the parts of the brick domain, which are hex8 solids and quad4 shells (`BrickDomain.lagrange_strain`, a kernel on the State; compared with FEBio on a quad4 shell patch), not for tet4 or for hex8 through `warp.fem`, and is written to the plot file; the principal strains (FEBio's log variables `E1`, `E2`, `E3`) are kept in the results. A `sliding-elastic` interface keeps FEBio's `contact gap` and `contact pressure` per primary facet in the results; they are not written. The plot file writer therefore knows three names (`displacement`, `stress`, `Lagrange strain`; `KNOWN_VARIABLES` in `io/xplt.py`), and the coverage report lists any other requested plot variable as "not written". The reaction force is kept in the results of every state and is not written to the plot file. `tests/test_strain_and_contact_output.py` compares the strains, the gap and the pressure with FEBio's log on `se_patch_to_target`.

**Scope.** How the variables a FEBio input asks for, in its plot file and its log file, are produced from a State. The writers themselves (`.xplt`, VTKHDF) are in pull request 5 and are not changed.

## 1. Summary

- **The writers take any variable; only three are written to a plot file.** Displacement, stress and, for the parts of the brick domain (hex8 and quad4 shells), Lagrange strain. The reaction force is kept in the results and not written.
- **The two application inputs ask for nine plot variables between them**, and the mitral input also asks for log data.
- **Log data matters most for verification.** FEBio's log has 12 digits; its plot file is single precision.
- **Proposal: a registry from FEBio's variable names to a kernel on the State**, with data moved to the host at output steps only.

## 2. From a State to a file

```mermaid
flowchart TB
    req["Output section of the input<br/>plot variables, log data"] --> reg["Registry<br/>FEBio name to producer"]
    state(["State at an output time"]) --> prod["Producer<br/>a kernel on the device, owned by<br/>a domain, a contact term or the system"]
    reg --> prod
    reg --> cov["Coverage report<br/>names not registered"]
    prod --> host["Copy to the host<br/>at output steps only"]
    host --> xplt[".xplt"]
    host --> vtk["VTKHDF"]
    host --> log["Log data<br/>for comparison with FEBio"]
```

## 3. What the inputs ask for

| Plot variable | Mitral | TPVR (file 3599) | FEBio class | Produced today | Would come from |
| --- | --- | --- | --- | --- | --- |
| `displacement` | yes | yes | `FEPlotNodeDisplacement` | yes | The State |
| `stress` | yes | yes | `FEPlotElementStress` | yes | Domain point data |
| `reaction forces` | | yes | `FEPlotNodeReactionForces` | kept in the results, not written | The system |
| `relative volume` | yes | yes | `FEPlotRelativeVolume` | no | Domain point data (J is already computed) |
| `Lagrange strain` | yes | yes | `FEPlotLagrangeStrain` | yes, for hex8 and quad4 shell parts of the brick domain (compared with FEBio on quad4 shells); not for tet4 | Domain point data (from F) |
| `shell thickness` | yes | yes | `FEPlotShellThickness` | no | Shell domain |
| `contact gap` | yes | yes | `FEPlotContactGap` | for a `sliding-elastic` interface, kept in the results, not written; not for the contact potential | Contact term |
| `contact pressure` | yes | yes | `FEPlotContactPressure` | as `contact gap` | Contact term |
| `discrete element force` | yes | | `FEPlotDiscreteElementForce` | kept in the results, not written | Spring domain |

The mitral input also has log data: `Ux;Uy;Uz;s1;E1` per element for seven element sets, `contact gap` per face, and `contact area` for the contact surface.

For the contact potential, FEBio reports as the gap the smallest pair distance found at an integration point, as the pressure the magnitude of the traction there, and as the area the sum over points whose traction is not zero (`FEContactPotential.cpp`). The contact term of a run keeps FEBio's contact area per state in the results; the gap and the pressure of a contact potential are not produced yet (those of a `sliding-elastic` interface are, see the status above).

## 4. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| Registry | A table from FEBio's name to a producer, with the data class the writer needs (per node, per element, per face) | The plot file writer of pull request 5 already takes any variable with its class |
| Producers | Each term offers the variables it owns through one call, `plot(state, name)` | Stress belongs to the domain that computed it; the gap belongs to the contact term. The domains have a first form of this call today, `plot(variable)` (`plot(variable, state)` on the brick domain), which returns a host array; contact terms return a dictionary from `results()` |
| Element values from point values | FEBio's rule for each variable, as the run path already follows for stress | The comparison is with FEBio's numbers |
| Log data | The same producers, with FEBio's log names (`Ux`, `s1`, `E1`) mapped to components and principal values | Log data is what the tests compare |
| Timing | Producers run on the device at output steps. One copy to the host per variable per output step | Follows the run path's rule for what crosses to the host |
| Memory | Results are streamed to the writer per output step | The run path keeps all results in memory, which the 200 states of an application would make large |
| Unknown names | Listed by the coverage report, and the run proceeds without them | An input should not be refused for a plot variable |

**Alternative considered.** Compute every derived variable on the host from displacement and stress after the run. It keeps the device code smaller. It cannot give contact or spring variables, and it repeats kinematics the domains already have.

## 5. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| O1 | How suite problems are compared. Of 374 suite inputs in the solid module, one requests log data; the suite's own stored results are step and iteration counts, the plot file size and one value | (a) Read FEBio's plot file from a pinned build run on the unmodified input (single precision). (b) Run FEBio on a copy with a log section added (12 digits) | (a) first: the input is unchanged and the plot file reader exists in pull request 5. (b) where 1e-7 is not enough | Steve |
| O2 | Where derived variables are computed | (a) On the device by the term that owns them. (b) On the host after the run | (a). The strain of the brick domain is built as (a); the element mean and the order of components are taken on the host. Still open | Warp team |
| O3 | Results in memory | (a) Stream each output step to the writer. (b) Keep all states, as the run path does | (a) for output. The adjoint keeps its own States ([sensitivity.md](sensitivity.md)) | Steve |
| O4 | Outputs as objectives | An output used in a gradient (a contact area, a strain, a chord force) must be a kernel on the State, so the tape can differentiate it | Producers are written as kernels with `inputs` and `outputs` declared, which serves both uses | Warp team |

## 6. Verification

FEBio test suite first. Of the 374 suite inputs in the solid module, all request `displacement` in the plot file, 368 request `stress` and 200 request `relative volume`, so those three producers can be checked on any suite problem FEBio-Warp runs. `co62` requests `contact gap` and `contact pressure`. No suite problem requests `truss stretch`.

The small inputs in `references/small_problems` log nodal displacements, velocities and reactions and element stress components at 12 digits. The reference of `se_patch_to_target` also logs the strain components, `E1` to `E3`, `contact gap` and `contact pressure`. The spring cases log `discrete element force`. References for `Lagrange strain` of hex8 and tet4 parts and for the gap of a contact potential would need those names added to the log of other cases.

## 7. Reserved

- `beam stress` and other beam variables.
- Variables for sticky and sliding contact.
- Output to OpenUSD, which the model note mentions.

## 8. Depends on

The results store and writers of pull request 5, and the `Term` contract of the run path.
