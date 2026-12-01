# Central model and FEBio input and output

Draft v0.3 for discussion, November 25, 2026. For Steve Maas, Jeff Weiss, the Warp team, Andras Lasso, and Ryan Black.  Happy Thanksgiving! 

**Status, November 27, 2026.** The code was merged to `main` (pull request 5) and has been run on CPU and on a GPU. The text below is the draft as reviewed, updated where the merge changed a fact.

Scope: the model object and the files that go in and out of it. Elements, assembly, solvers, time stepping, contact and materials are separate designs, each with its own note since. A minimal version of some of them exists in the draft only so the model could be exercised end to end, as Steve suggested; section 7 says what that was.

**Layout.** This note follows the layout of the design set: a flow diagram, what has been explored, and decision points with options and a proposal (sections 8 and 9). The [design overview](overview.md) shows where it sits, [remaining areas](remaining_areas.md) lists every decision by reviewer, and the [work plan](work_plan.md) says what depends on it.

## 1. Summary

- **One model object in the middle.** A host-side `Model` holds what a FEBio input means, with FEBio's names and IDs. The reader fills it, compile reads it, the writers take results back out through it. Nothing else passes data between these parts.
- **FEBio's files are the fixed standard.** A spec 4.0 `.feb` is read as written and written back so FEBio runs it. Results are written as `.xplt` in the layout FEBio writes today.
- **Our own reader and writers,** as Steve recommended: no third-party library in the path, and only the standard library and NumPy for `.feb` and `.xplt`, so they load in 3D Slicer.
- **Nothing is dropped.** A feature the code does not yet interpret is carried, written back unchanged, and listed by a coverage report that decides whether a model can run.
- **Input is needed on seven points** in section 6: two for the FEBio team, two for the Warp and Newton team, three for Andras on the Slicer side.

## 2. Big picture

```mermaid
flowchart TB
    feb([".feb, spec 4.0"]) --> reader["read_feb"]
    slicer["3D Slicer / SlicerHeart<br/>VTK mesh"] <--> adapter["VTK adapter"]
    code["Model built in code"] --> model
    reader --> model
    adapter <--> model
    model["<b>Model</b><br/>host, NumPy, FEBio names and IDs"]
    model --> writer["write_feb"] --> feb2([".feb that FEBio or FEBio-Warp runs"])
    model --> cov["Coverage report<br/>runnable, or the list of what is missing"]
    cov --> compiled["CompiledModel and State<br/>device, Warp<br/><i>the system of the run path attaches here</i>"]
    compiled --> results["<b>Results</b><br/>host, keyed by FEBio plot-variable names"]
    results --> registry["Output registry<br/>plot variables, log data"]
    registry --> xplt([".xplt for FEBio Studio"])
    registry --> hdf(["VTKHDF for Slicer and ParaView"])
    registry --> log(["Log file and data files"])
    xplt ~~~ log
    results --> adapter
    later["Later: Newton, OpenUSD"] -.- model
```

| Object | Lives on | Holds | FEBio counterpart |
| --- | --- | --- | --- |
| `Model` | Host, NumPy | Everything the input file defines | `FEModel`, `FEMesh` |
| `CompiledModel` | Device, Warp | Numbering and device arrays built from a `Model` | `FEModel::Init`, domains |
| `State` | Device, Warp | The solution at one time | Node and material-point data |
| `Results` | Host, NumPy | Output states, by FEBio plot-variable name | What `FEBioPlotFile` writes |

Data moves host to device once, when a `Model` is compiled, and device to host at output steps.

## 3. The model

### What it holds

| Part | Stored as | From `.feb` section |
| --- | --- | --- |
| Nodes | `(N, 3)` float64 coordinates and the FEBio node IDs; the `Nodes` blocks by name | `Mesh/Nodes` |
| Element blocks | Per part: element type string, `(E, k)` int32 zero-based connectivity, FEBio element IDs | `Mesh/Elements` |
| Node sets, element sets | Index or ID arrays by name | `Mesh/NodeSet`, `Mesh/ElementSet` |
| Surfaces | Facets as node-index arrays with their type and ID | `Mesh/Surface` |
| Other mesh items | Records (see below): edges, surface pairs, discrete sets; read through methods of the mesh (`edge`, `surface_pair`) | `Mesh/Edge`, `SurfacePair`, `DiscreteSet` |
| Part lists | Part names by list name, and the element set `@part_list:Name` FEBio makes of each | `Mesh/PartList` |
| Materials | ID, name, type string, and a record of parameters | `Material` |
| Domains | Part, material, kind (solid, shell, beam), and a record of settings | `MeshDomains` |
| Mesh data | Arrays where the rows are regular (shell thickness); records otherwise | `MeshData` |
| Boundary conditions, loads, contact | Records | `Boundary`, `Loads`, `Contact` |
| Load controllers | ID, type, points as an `(n, 2)` array, and FEBio's interpolation | `LoadData` |
| Steps | Control settings as a record, and the features each step adds | `Control`, `Step` |
| Output requests | Record | `Output` |
| Anything else | Records, in file order | `Globals`, `Initial`, `Rigid`, `Constraints`, `Discrete`, ... |

### Three rules

- **IDs round-trip.** Arrays use zero-based contiguous indices. The file's node and element IDs are kept beside them and used again on output.
- **FEBio's vocabulary.** Type strings (`neo-Hookean`, `zero displacement`, `elastic-shell`) and parameter tags (`E`, `v`, `shell_thickness`) are kept exactly. Code looks features up by these names.
- **Unknown is reported, never dropped.** A section the reader cannot place is recorded as an issue and blocks a run.

### Mesh as arrays, everything else as records

The mesh is bulk data and becomes arrays. Every other feature is kept as a `Record`: a small tree with the tag, attributes, value and children exactly as in the file, with numbers parsed.

```python
Record(
    tag="material",
    attrs={"id": "1", "name": "Valve", "type": "isotropic Lee-Sacks"},
    children=[Record("density", value=1e-9), Record("c0", value=...), ...],
)
```

A record also keeps the text as it stood in the file and writes it back while the value is unchanged. It loses nothing, which is what lets every input in section 7 read and write back equal, including features and modules FEBio-Warp will not implement for a long time. The cost is that a record is not validated when it is read: a misspelled parameter is caught later, by the coverage report. Whether features should be typed classes in the model is question 1.

### Where FEBio-Warp differs from FEBio, and why

| FEBio | Here | Reason |
| --- | --- | --- |
| Objects per node, element, material point | Flat arrays | Warp kernels operate on arrays |
| The model carries the current solution | `State` is separate from `Model` | Several states per model: output history, and reverse-mode differentiation. Newton makes the same split |
| The model changes as it runs | `Model` is frozen once built; time-dependent values are evaluated from it | One source of truth on the host; see section 6 |
| Parameters default in constructors | A parameter missing from the file is refused for materials | No table of FEBio defaults exists here yet; see question 2 |

### How the parts use it

```python
from warp_febio.io import read_feb, write_feb, write_xplt

model = read_feb("valve.feb")  # reader fills the model

model.mesh.nodes  # (N, 3) float64
model.mesh.block("Part3").connectivity  # (E, 4) int32, zero-based
model.mesh.node_set_indices("@surface:Pressure1")  # FEBio's set references resolve here
model.mesh.find_element_set("@part_list:Chordae")  # a part, an element set, or the set of a part list
model.material("Valve").value("c0")  # by FEBio tag
model.load_controller(1).value(0.5)  # FEBio's interpolation and extend modes, points in file order
model.plot_variables()  # what the file asks to be written

write_feb(model, "valve_copy.feb")  # a file FEBio runs
write_xplt(model, results, "valve.xplt")  # results, through the model's IDs and sets
```

The model layer imports only NumPy, so it is the attachment point for Slicer, for tests, and later for other platforms, without Warp or a GPU.

## 4. Input and output

| Piece | Follows | Depends on |
| --- | --- | --- |
| `.feb` reader | FEBio spec 4.0 only | Standard library, NumPy |
| `.feb` writer | Spec 4.0, section order of FEBio Studio's exporter | Standard library, NumPy |
| `.xplt` reader and writer | `FEBioPlotFile`, plot version 0x0035, single precision | Standard library, NumPy |
| VTKHDF writer | VTKHDF 2.0, one file for all steps, double precision | h5py |
| VTK adapter | `vtkUnstructuredGrid` to and from the model | VTK |

- **Reader.** Mesh blocks are converted in bulk, not row by row. Older spec versions are refused with a message; FEBio Studio converts them.
- **XPLT.** There is no written specification, so the writer follows `FEBioPlotFile.cpp` and was checked against files FEBio wrote. Mesh, sets, parts and the dictionary are laid out as FEBio lays them out, so a FEBio-Warp file lines up item for item with FEBio's for the same input.
- **Element sets and node sets.** Node sets and surfaces hold node indices; element sets hold FEBio element IDs, since a set can span parts.
- **References with a prefix.** Where a node set is expected FEBio also takes `@surface:Name`, `@edge:Name`, `@elem_set:Name` and `@part_list:Name` (`FEModelBuilder::FindNodeSet`); `Mesh.node_set_indices` resolves all four. No other prefix of this kind is in FEBio's reader at `e4df3f8`.
- **Part lists.** Kept as FEBio keeps them, by our reading of `FEBioMeshSection4::ParsePartListSection` and `FEBModel::BuildPart` at `e4df3f8`. `<PartList name="N">A,B</PartList>` is a name and its part names, cut at the commas and trimmed (`Mesh.part_lists`, FEBio's `FEBModel::PartList`). Of each list FEBio makes a domain list called `N` and an element set called `@part_list:N`, prefix included, with the elements of the parts in the order of the list; `Mesh.add_part_list` does both (`Mesh.domain_list`, and an entry of `Mesh.element_sets` under that full name). Nothing resolves the prefix: an `elem_set` attribute finds the set by plain lookup, as with `FEMesh::FindElementSet`, so body loads, log data and the plot file have it with no code of their own, and the list is not reached by its bare name. A `<SurfacePair>` may name `@part_list:N` where a surface is expected; FEBio's reader then makes a surface called `N`, the boundary of the parts (`FEBModel::Part::FindSurface`, `FEMesh::DomainBoundary`): every face that no other element has, or that only an element outside the list has, where a shell element is its own one face and a truss has none. The reader adds that surface to the mesh (`Mesh.add_part_list_surfaces`, with FEBio's face numbering for hex8, penta6, tet4, quad4 and tri3), so a log request can name it as in FEBio. The writer writes the list, not the set or the surface made of it. Each case below was run in FEBio 4.13.0 (`tests/test_part_lists.py`, `tests/test_part_list_surfaces.py`). One is not followed: a name in a list that is not a part. FEBio's source asserts on it, and a build without assertions leaves the name out of the set without a message, so a body load on the list misses that part, or acts on every part when no name is left. The mesh holds what FEBio would (`Mesh.unknown_parts`), and the coverage report refuses the model, with the list and the name, whether or not anything uses the list ([deviations.md](deviations.md), row 8g and question 21). An empty name, which a comma before the closing line break gives, is no misspelling and is left out as FEBio leaves it out; a list left with no part at all is refused. Refused too, where FEBio stops reading: a list defined twice, a list without a name in it, a reference to a list that is not there, a list named by a surface pair that stands before it in the file, and, as a surface, a list with a name that is not a part or with no facet. One difference in a corner: where three or more elements share a face, FEBio takes the first neighbor it finds at the first node of the face, and this code the first in mesh order.
- **Slicer.** `model_to_vtk` gives a grid with FEBio IDs and, for a result, displacement and stress. `model_from_vtk` turns a mesh made in Slicer into a model that `write_feb` saves. The VTKHDF file holds the plot variables the input requests, under FEBio's names ([output.md](output.md), section 3.4). The SlicerHeart modules themselves are not written yet.
- **Coverage report.** `python -m warp_febio inspect model.feb` lists every feature in a model by its FEBio name and whether it is implemented. It is the contract between the model and whatever runs it: one unsupported feature and the model is refused, with the list.

## 5. What is deliberately left open

- **The device side.** `CompiledModel` and `State` exist in the draft in the simplest form that works. Their layout should follow from the element, assembly and solver designs, not precede them.
- **Typed access to features.** Compile currently reads records directly. If records stay (question 1), small typed views can be added per feature as each is implemented.
- **Mesh data beyond shell thickness.** Per-element material axes, which the TPVR inputs carry, are read from their records into one frame per element when a part is built (`materials/febio.py`, `element_axes`). The records stay as read, so a file is written back unchanged.
- **FEBio's defaults** (question 2).
- **Units in the plot file.** FEBio writes the model's units into the plot file header and dictionary; the writer here does not yet.
- **Comments.** XML comments in an input are not kept when it is written back.
- **Results beyond displacement and stress.** The results store and the XPLT dictionary take any variable. Since November 29 the plot file writer takes its variables from the output registry, which holds the nineteen plot variables listed in [output.md](output.md), and FEBio's log data is written.

### Newton and OpenUSD

Both attach to the model layer, so neither needs changes to the reader or the writers. This note does not design them; the reference is kept so the model stays compatible.

| Platform | How it attaches | Known limits |
| --- | --- | --- |
| Newton | A Newton model is built from the model's arrays. `compile` and `state` already follow Newton's `finalize` and `Model.state` calls. | Newton's builder has particles, springs, edges, triangles and tetrahedra, and its arrays are single precision (questions 3 and 4). |
| OpenUSD | Mesh and results are written from the model and the results store, with FEBio IDs and parameters as attributes. | `UsdGeom.TetMesh` is the volumetric prim we found; hex8, wedge and shells with thickness have no direct counterpart. |

Earlier trials, reported in the I/O proposal (section 9) and not repeated here: tetrahedra, triangles and springs from `.feb` files built Newton models, tetrahedra round-tripped through `UsdGeom.TetMesh`, and results were written as time-sampled meshes. The model keeps the original connectivity and IDs for every element type, which leaves each route open.

## 6. Input needed

Questions were kept to those we could not settle ourselves. Each was checked against the FEBio source (`552138d`), a FEBio run, Newton (`fc9d2db`), SlicerHeart (`9de69e7`) or the installed Warp before being written, and what was found is stated with it. Points we could settle are listed after the questions.

**For Steve and Jeff (FEBio)**

1. **Records or typed features.** FEBio builds a typed object per feature with declared parameters. The draft stores features as generic records under FEBio's names and interprets them at compile. With records, all 538 suite inputs and the open application inputs read and write back equal, including modules we do not implement. Would you keep records as the stored form and add typed access where a feature is implemented, or declare typed features in the model from the start, as FEBio does?
2. **Parameter defaults.** An input need not list every parameter; FEBio fills the rest from its constructors. Our plan is to generate a table of defaults from FEBio itself, with a small program that walks `FECoreKernel`'s factory list and each class's parameter list, rather than transcribe constructors by hand. Is there already an export of that registry we should use instead? We found none among the command-line options in `FEBioApp.cpp`.

One request, restated (November 29, 2026). FEBio Studio's own reader now loads our plot files and sees in them what it sees in FEBio's (section 7, "Results in FEBio Studio"), so the reader-level check is done. What remains is the window: if `hex8_neo_hookean_warp.xplt` and `quad4_shell_neo_hookean_warp.xplt` in `references/single_element/febio_warp/` display as FEBio's own in `references/single_element/febio/` do, that closes the last check on the writer. Two points came up with the `fbs` module that may be of use to you; both are our reading of FEBio Studio at `6838094` and may be wrong:

- In `xpltFileReader::Load` (`XPLTLib/xpltFileReader.cpp`), the local `FileStream fs(m_fp, false)` of line 75 is still alive when `Close()` on line 117 closes the same `FILE`, and its destructor then flushes it. valgrind reports reads and writes inside the freed block from that call, on every plot file, FEBio's included. In the `fbs` module this ended the Python process on some files, depending on what had been allocated before. Ending the scope of `fs` before `Close()` would be the smallest change we can see; we have not made it.
- `post.ReadPlotFile` (`PyLib/PyFBSPost.cpp`) does not look at what `Load` returns, so a file that is cut short gives a model with fewer states and no error. A field's class, type and format are not exposed either. Neither blocks us.

**For the Warp team (Warp and Newton)**

3. **Precision where a FEBio-Warp model meets Newton.** The model and state here are float64, which the comparison with FEBio needs. Newton's model and state arrays are `wp.vec3`, single precision (`particle_q` in `newton/_src/sim/model.py`). Would you cast at the boundary each step, or is there a double-precision path in Newton we should target?
4. **Elements Newton does not have.** Newton's builder adds particles, springs, edges, triangles and tetrahedra. The valve and device models need hex8, wedge and quad4 shells with thickness. We see two extension points, `SolverBase` and `ModelBuilder.add_custom_attribute`. For a FEBio-Warp body in a Newton scene, would you have FEBio-Warp run as its own solver and expose only its surface and nodes to Newton for contact and display, or carry the extra element data in the Newton model as custom attributes?

**For Andras (Slicer and SlicerHeart)**

5. **How SlicerHeart gets the code.** The model and file layers need only NumPy and the standard library, and the package now installs them without Warp (Warp is an optional extra; installed, it is about 380 MB). SlicerHeart already installs packages on demand (`slicer.util.pip_install('geomdl')` in ValveFemExport). Would you install the package by pip from the module, or keep a copy of the model and I/O files inside SlicerHeart?
6. **Units and coordinate system.** ImportExportSimulationModel converts between LPS and RAS and between unit systems, and stores the units with the imported model. The VTK adapter here passes coordinates through unchanged. FEBio inputs can declare units in `Module` (the open TPVR inputs say `mm-kg-s`); the model carries that string. Should a FEBio model enter Slicer through ImportExportSimulationModel, with the adapter supplying the grid and the declared units, so conversion stays in one place?
7. **A FEBio model in the scene.** The adapter gives one `vtkUnstructuredGrid` with a `part` cell array, FEBio node and element IDs as arrays, and shells as surface cells. Node sets, surfaces, shell thickness and boundary conditions are not put in the scene yet. What scene representation would you want for those (arrays on the one model node, a node per part, markups), given how FEBioMeshIO and ValveFemExport work today?

**For Ryan, for information.** The 15 test inputs in FEBioMFEMiFSI (`e50d0ae`) read and write back equal. The plugin's module, solver, materials and boundary conditions are carried as records. From its source, the plugin takes nodes, domains and facet sets from FEBio's mesh, all of which the model holds, and three path parameters (`folder_path`, `final_state_folder`, `file_name`) that point outside the input file. No question for now.

**Settled without asking**

- **A frozen model is enough for the applications.** The FEBio feature that changes the mesh during a run is the mesh adaptor. Nine suite inputs use one; none of the eight open valve and TPVR inputs do.
- **Device form of the mesh: plain arrays per block.** Every `warp.fem` geometry in 1.19.0 has a single cell type (`Hexmesh`, `Tetmesh`, `Quadmesh3D`, `Trimesh3D`, grids), and the TPVR input mixes four. A `warp.fem` geometry can be built from a block where one exists.
- **Newton's calling conventions.** `compile(model, device)` plays the role of `ModelBuilder.finalize(device)`, and `CompiledModel.state(requires_grad=...)` follows `Model.state(requires_grad=...)`.
- **Files that point at other files.** FEBio has an `Include` section, and its older geometry sections accept a `from` attribute. The reader does not follow either; it reports them and the model does not run. None of the inputs in section 7 uses either.

**Reported, no reply needed**

- FEBio 4.13.0 plot files from our source build carry uninitialized bytes after the terminator of the 64-byte name fields and in facet padding, so two runs of one input are not byte-identical. The FEBio 4.9 files in the repository have zeros there. We compare parsed content.
- The log file `format` attribute prints values at 6 digits; without it FEBio prints 12.
- When a shell part has both a domain `shell_thickness` and thickness element data, FEBio uses the element data (found by running each case).
- Suite inputs `sh48` and `sh50` attach shells to solid elements; FEBio ties them through `FESSIShellDomain::FindSSI`. The open valve and TPVR inputs do not have this.

## 7. How it was tested

First on CPU; on November 27 the tests were also run on a GPU (a workstation with two Quadro RTX 8000 (Warp 1.19.0, driver 580.82.07)) with the same results. FEBio is 4.13.0 built from source at `552138d` with GCC and without MKL, a provisional build and not a release.

**Reading and writing inputs**

| Inputs | Count | Read | Write and re-read equal |
| --- | --- | --- | --- |
| FEBio test suite, model inputs (`986005f`) | 538 | 538 | 538 |
| Open TPVR inputs (FEBio model repository, 60,256 to 90,138 nodes) | 6 | 6 | 6 |
| Open mitral inputs | 2 | 2 | 2 |
| FEBioMFEMiFSI test inputs | 15 | 15 | 15 |
| Reference inputs in this repository | 11 | 11 | 11 |

- The suite covers solid, biphasic, multiphasic, fluid, fluid-FSI and solute modules; all are read and carried.
- "Equal" compares everything the reader stores. The writer places top-level sections where FEBio Studio writes them, so their order can differ from the input; six suite inputs are written in a different section order (`ar08`, `ar09`, `cr04`, `mp06`, `mp07`, `mp08`) with the same content.
- A section that appears more than once is written each time, and extra attributes on `Elements` and `step` are kept. An attribute the model has no place for, or a set name used twice, is reported as an issue. None of the 538 suite inputs raises one.
- A 65,011-node TPVR input reads in 1.4 s and writes in 1.7 s.
- FEBio ran inputs written by `write_feb`, including ones built from VTK meshes, and produced log output identical to its runs of the originals.

**Plot files**

- Five FEBio 4.9 plot files in the repository, read and written again, are identical byte for byte.
- For the same input, a FEBio-Warp plot file equals FEBio's in every non-float field (nodes, domains, sets, surfaces, parts, dictionary, state times and flags) and in size apart from the software name.
- VTKHDF files read back in double precision with VTK 9.7.2's `vtkHDFReader`, every step.

**The model, exercised end to end.** To check that the model carries what a run needs, the draft includes a minimal path behind it: hex8 solids and quad4 `elastic-shell` elements, `neo-Hookean`, fixed and prescribed displacements, and a static Newton solve. This path is a test fixture, not a proposed design for those parts.

| Input | Compared with FEBio through | Largest relative difference |
| --- | --- | --- |
| One hex8; one quad4 shell | Log data, 12 digits | 2e-12 |
| 8-element hex block; 9-element curved shell patch | Log data | 4e-12 |
| Six suite inputs (`sh52`, `mi06`, `mi24`, `oi06`, `mi25`, `oi10`) | Plot file, single precision | Equal in single precision for three; 1e-5 for three at FEBio's default tolerances, and equal once FEBio's tolerances are tightened |

- The same results were obtained with materials taken from the material layer (pull request 2) and with Warp's own linear solvers (`warp.optim.linear`).
- When this was written the coverage report refused the other 532 suite inputs and all open application inputs and listed why. It accepted 23 suite inputs and the open mitral closure input on November 28, and accepts 37 of the suite's 374 solid-module inputs on November 29 (`tools/suite_scoreboard.py --no-run`); for the open clip input it lists rigid bodies, joints and sticky contact ([valve_workflow.md](valve_workflow.md)).

**Automated tests.** The tests of `tests/test_io_model.py` cover the above. On `main`, with the material layer present, all run; the two that need VTK run where the dev extra is installed. They do not need FEBio, since its outputs are stored under `references/`.

**Results in FEBio Studio.** FEBio Studio has a Python module, `fbs`, whose `post.ReadPlotFile` uses the reader of the FEBio Studio window (`xpltFileReader`). `tests/test_febio_studio_plot_files.py` runs each input below, writes its plot file, loads it and FEBio's file for the same input with that reader, and compares what the reader reports: node and element IDs, connectivity, the part of each element, faces, material and part names, surfaces, node and element sets, the states and their times, the data fields with their components, and every component of every field at every state as `Evaluate` returns it, at nodes, elements and faces. The class, type and format of each variable, which `fbs` does not expose, are compared through our own reader.

| Input | Adds | Result (CPU and GPU, November 29, 2026) |
| --- | --- | --- |
| `single_element/hex8_neo_hookean` (also the stored `febio_warp` file) | One hex8, one material | Same |
| `single_element/quad4_shell_neo_hookean` (also the stored file) | One quad4 shell | Same |
| `single_element/hex8_pressure` | A surface | Same |
| `single_element/hex8_pressure_autostep` | States at the automatic time stepper's times | Same |
| `small_meshes/tet4_block` | tet4 | Same |
| `small_meshes/hex_block`, `shell_patch` | Several elements | Same |
| `small_meshes/two_material_pressure` | Two parts and materials, named sets | Same |
| `small_problems/vo_fold_with_chords`, on FEBio's path | Springs as discrete domains, a contact surface with gap, pressure and area, shell thickness, reaction forces: 21 fields | Same |
| `small_problems/ch_truss_chords`, on FEBio's path | Truss elements, `truss stretch` | Same |

- "Same" is exact for structure. Values are compared at rtol 1e-5 and atol 1e-7, since a plot file is single precision; on CPU every value was equal bit for bit except stress in the initial state, where FEBio writes 0 and we write round-off near 1e-16.
- The module is not available as a package. `tools/build_fbs.sh` builds it from source beside the repository (FEBio Studio `6838094`, `master`, with FEBio `32ae206`, `master`; FEBio Studio's `master` does not build against the FEBio `develop` commit of our references), and the tests find it through `WARP_FEBIO_FBS_MODULE` and are skipped without it. CI does not have it, so these tests run on a workstation. The FEBio team has said it will look into publishing the module as a package. The tests already look for an installed `fbs` when the variable is not set, so once a package exists they run wherever it is installed, CI included, and the build script can go.
- A failed load does not raise in `fbs`, so the compare checks counts against FEBio's file and against our own reader. Tests of the compare itself show that a truncated file, a wrong chunk size, a wrong variable type, a changed value and a missing variable each fail with a message that names the difference.
- The reader has a fault that can end the process (see the request to the FEBio team in section 6). The load therefore runs in a child process, with an allocator setting that kept it from failing on all thirteen FEBio plot files under `references/`. That setting is a stopgap.
- Not covered yet: several steps, dynamics with many states, rigid parts, and the valve closure. Each is a row to add to the test once FEBio's plot file for the input is stored. `.feb` files written by `write_feb` are not covered: `fbs` has no model reader outside the FEBio Studio program at this commit.

**Not checked**

- Nothing was opened in the FEBio Studio window or in 3D Slicer. FEBio Studio's reader was run on the plot files (above); that does not show how the window draws them.
- The tests have been run on a GPU; no timing has been taken there.
- The FEBio references are from a source build without MKL.

## 8. Initial explorations

A summary of section 7, in the form used across the design notes.

| Explored | Result | Where |
| --- | --- | --- |
| Reading and writing back every model input of the FEBio test suite | 538 of 538 equal | Section 7 |
| The open user project models: six TPVR inputs, two mitral inputs | Read and written back equal | Section 7 |
| FEBio running inputs written by `write_feb` | Log output identical to its runs of the originals | Section 7 |
| Plot files: FEBio 4.9 files read and written again | Identical byte for byte | Section 7 |
| A minimal run behind the model (hex8, quad4 shell, static) against FEBio | 2e-12 to 4e-12 from log data; six suite inputs through the plot file | Section 7 |
| Building Newton models and OpenUSD meshes from the model | Earlier trials, section 5 | I/O proposal |
| Plot files loaded by FEBio Studio's reader (`fbs`, FEBio Studio `6838094`) | Ten inputs, among them springs, trusses and contact output: same mesh, parts, sets, states and values as FEBio's files | Section 7 |
| Opening results in the FEBio Studio window or 3D Slicer | Not explored | |
| A GPU run | The tests pass on a GPU (November 27); no timing | |

## 9. Decision points

Each row summarizes a question of section 6, where the full text and what was checked are given. IDs follow the scheme of the design set (M for the model and I/O).

| ID | Decision | Options | Proposed | For | Detail |
| --- | --- | --- | --- | --- | --- |
| M1 | How features are stored in the model | (a) Generic records under FEBio's names, with typed access added where a feature is implemented. (b) Typed feature classes from the start, as FEBio | (a). It is what lets every suite input round-trip, including modules not implemented | Steve, Jeff | Question 1 |
| M2 | Where FEBio's parameter defaults come from | (a) A table generated from FEBio's own registry by a small program. (b) Transcribed by hand. (c) An existing export, if there is one | (a), unless (c) exists | Steve | Question 2 |
| M3 | Precision where a FEBio-Warp model meets Newton | (a) Double here, cast at the boundary each step. (b) A double-precision path in Newton | (a) is the working assumption | Warp team | Question 3 |
| M4 | Elements Newton does not have | (a) FEBio-Warp runs as its own solver and exposes nodes and surfaces. (b) Extra element data carried in the Newton model | (a) is the working assumption; the run path's step has that shape | Warp team | Question 4 |
| M5 | How SlicerHeart gets the code | (a) Installed by pip from the module. (b) A copy of the model and I/O files inside SlicerHeart | Open | Andras | Question 5 |
| M6 | Units and coordinate system on the way into Slicer | (a) Through ImportExportSimulationModel, so conversion stays in one place. (b) In the adapter | (a) | Andras | Question 6 |
| M7 | A FEBio model in the Slicer scene | Arrays on one model node, a node per part, or markups for sets and conditions | Open | Andras | Question 7 |
| M8 | The test fixture in this draft | The run path draft found two places where the fixture differs from FEBio (the iteration count given to the time step controller, and the reformation limit). (a) Correct the fixture here. (b) Leave it, since the run path replaces it | Decided November 27: (a). The fixture was corrected before the merge, so it steps as FEBio does while it remains | Steve, MJ | Run path note, section 8 |
| M9 | How a suite problem is compared with FEBio | Plot file from a pinned build, or a copy of the input with log data added | See decision O1 in the [output note](output.md#5-decision-points) | Steve | |

For gradients: the model is frozen once built and `State` is separate from it. That split is what the adjoint of the run path relies on, and it is the reason for the fourth row of the table in section 3.

## 10. Depends on, and what depends on it

Nothing in the package comes before the model. Everything after it reads the model through binding functions: materials, contact, the run path and the comparison runner. In the [work plan](work_plan.md) it is item A of the spine.
