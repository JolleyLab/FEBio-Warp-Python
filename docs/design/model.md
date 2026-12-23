# Central model and FEBio input and output

The model object and the files that go in and out of it: the `.feb` reader and writer, records,
part lists, the coverage report, the plot file, VTKHDF and the VTK adapter for 3D Slicer. What a
run writes is in [output.md](output.md). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **One model object in the middle.** A host-side `Model` holds what a FEBio input means, with
  FEBio's names and IDs. The reader fills it, the run path builds its system from it, and the
  writers take results back out through it.
- **FEBio's files are the standard:** spec 4.0 `.feb` in and out, `.xplt` in FEBio's layout. Our
  own reader and writers, as Steve recommended, need only NumPy, so they load in 3D Slicer.
- **Nothing is dropped.** A feature the code does not interpret is carried as a record, written
  back unchanged, and listed by the coverage report, which refuses a model it cannot run.
- **Refused:** a spec other than 4.0, included files, compressed plot files, and inputs FEBio
  itself stops on (section 4).

## 2. Big picture

```mermaid
flowchart TB
    feb([".feb, spec 4.0"]) --> reader["read_feb"] --> model
    slicer["3D Slicer<br/>VTK mesh"] <--> adapter["VTK adapter"] <--> model
    model["<b>Model</b><br/>host, NumPy, FEBio names and IDs"]
    model --> writer["write_feb"] --> feb2([".feb"])
    model --> cov["Coverage report"] --> system["System and State<br/>device, Warp"]
    system --> results["<b>Results</b><br/>host, by plot-variable name"]
    results --> registry["Output registry"]
    registry --> xplt([".xplt"])
    registry --> hdf(["VTKHDF"])
    registry --> log(["Log and data files"])
```

| Object | Lives on | Holds | FEBio counterpart |
| --- | --- | --- | --- |
| `Model` (`model/model.py`) | Host, NumPy | Everything the input defines | `FEModel`, `FEMesh` |
| `System` (`assembly/system.py`, built by `build_system`) | Device, Warp | Field table and terms built from a `Model` | `FEModel::Init`, domains |
| `State` (`assembly/system.py`) | Device, Warp | The solution at one time | Node and material-point data |
| `Results` (`results.py`) | Host, NumPy | Output states, by FEBio plot-variable name | What `FEBioPlotFile` writes |

Data moves to the device once, when the system is built, and back at output steps. `compiled.py`
holds the coverage function `inspect`, which the run path extends (`inspect_model`), and the
minimal static path of section 7.

## 3. The model

| Part | Stored as | From `.feb` section |
| --- | --- | --- |
| Nodes | `(N, 3)` float64, FEBio node IDs, the `Nodes` blocks by name | `Mesh/Nodes` |
| Element blocks | Per part: type, `(E, k)` int32 zero-based connectivity, element IDs | `Mesh/Elements` |
| Node sets, element sets | Node indices; element IDs, since a set can span parts | `Mesh/NodeSet`, `ElementSet` |
| Surfaces | Facets as node-index arrays with their types, and facet IDs | `Mesh/Surface` |
| Part lists | Part names by list, and the element set `@part_list:Name` | `Mesh/PartList` |
| Other mesh items | Records, read through `Mesh.edge` and `Mesh.surface_pair` | `Edge`, `SurfacePair`, `DiscreteSet` |
| Materials, domains | ID or kind, name, type or material, and a record | `Material`, `MeshDomains` |
| Mesh data | An `(n, k)` array where the rows are one per item, `lid` 1 to n in order; else a record | `MeshData` |
| Load controllers | ID, type, record, points as `(n, 2)` in file order | `LoadData` |
| Steps | Control as a record, and the features each step adds | `Control`, `Step` |
| Everything else | Records, in file order | `Boundary`, `Loads`, `Contact`, `Output`, `Rigid`, ... |

IDs round-trip: arrays use zero-based indices, with the file's IDs beside them. Type strings and
parameter tags are kept exactly, and code looks features up by them. What the reader cannot place
becomes an `Issue`, which the coverage report lists as not supported.

**Records.** Every feature that is not mesh is a `Record`: tag, attributes, parsed value and
children, with the text as written, which is written back while the value is unchanged (`0.10`
stays `0.10`). It loses nothing, so modules FEBio-Warp does not implement round-trip. It is not
validated when read: a parameter tag a material does not know is refused by the coverage report
(`materials/febio.py`). Records or typed features is question 1.

**Load controllers.** `LoadController.value(t)` follows `PointCurve::value` and `ExtendValue`
(`FECore/PointCurve.cpp`, `e4df3f8`) with FEBio's arithmetic: `LINEAR`, `STEP`, `SMOOTH`,
`SMOOTH STEP`, the four extend modes, points in file order under FEBio's binary search
([deviations.md](deviations.md), section 4). A `math` controller is a function of `t`
(`model/math_expression.py`); `var` entries and other interpolations are refused.

**Where it differs from FEBio.** None of these changes a result.

| FEBio | Here | Reason |
| --- | --- | --- |
| Objects per node, element, material point | Flat arrays | Warp kernels operate on arrays |
| The model carries the current solution | `State` is separate | Several states per model: output, restart, the adjoint. Newton makes the same split |
| The model changes as it runs | A run does not change the `Model`; time-dependent values are evaluated from it | One source of truth on the host; a user may edit it between runs ([restart.md](restart.md)) |
| Parameters default in constructors | A missing material parameter is refused, apart from the few a material records (`param_defaults`) | No table of FEBio's defaults here (question 2) |


Lookups go by FEBio's names (`Model.material`, `Mesh.find_element_set`, `Model.plot_variables`), and the model layer imports only NumPy (`tests/test_io_model.py`, `WithoutWarp`).

**Gradients.** The model and the files are host data and carry none. Parameters and positions
enter device arrays when the system is built, and gradients attach there
([sensitivity.md](sensitivity.md)); the separate `State` is what the adjoint relies on.

## 4. Input and output

| Piece | Follows | Needs |
| --- | --- | --- |
| `.feb` reader and writer (`io/feb.py`) | Spec 4.0; section order of FEBio Studio's `FEBioExport4` | Standard library, NumPy |
| `.xplt` reader and writer (`io/xplt.py`) | `FEBioPlotFile`, plot version 0x0035, single precision | Standard library, NumPy |
| VTKHDF writer (`io/vtkhdf.py`) | VTKHDF 2.0, all steps in one file, double precision | h5py |
| VTK adapter (`io/vtk_adapter.py`) | `vtkUnstructuredGrid` to and from the model | VTK |
| State file (`io/state_file.py`) | This package's `.npz` ([restart.md](restart.md), section 12) | NumPy, Warp |

**Reader.** Older specs are refused; FEBio Studio converts them. Reported as issues: a section with
a `from` attribute, `Include`, an unknown top-level section (all carried), a material or part name
used twice (FEBio refuses both), a set name used twice, an attribute the model has no place for, a
top-level `Control` beside `Step`. A node ID not in the mesh, duplicate node IDs, or an element
with the wrong number of nodes stop the reader with `FebFormatError`, naming the item. Of a
parameter given twice, `Record.child` and `Record.get` give the last, the value FEBio keeps. Not
followed, and not reported: FEBio merges a component given twice (`solver`, `elastic`) into the
first, and keeps a load curve of an earlier entry when the last has none.

**Writer.** Top-level sections go where FEBio Studio writes them, so their order may differ from
the input's; their content does not. A repeated section is written each time; extra attributes on
`Elements` and `step` are kept; XML comments are not. A changed number is written with `repr`, the
shortest text that reads back to the same double.

**Plot file.** With no written specification, the writer follows `FEBioPlotFile.cpp` and
`PltArchive.h`: one domain per part with the material ID as part ID, surfaces also as facet sets,
sets, parts and dictionary as `WriteMeshSection` lays them out, so a file lines up item for item
with FEBio's. Variables come from the output registry (`output/registry.py`). Units are not written from a model (FEBio writes
them into the header and dictionary); a plot file read and written again keeps its own.

**References with a prefix.** Where a node set is expected FEBio also takes `@surface:Name`,
`@edge:Name`, `@elem_set:Name` and `@part_list:Name` (`FEModelBuilder::FindNodeSet`, `e4df3f8`);
`Mesh.node_set_indices` resolves all four, to the nodes of the item once each. No other prefix of
this kind is in FEBio's reader at that commit.

**Part lists.** As FEBio keeps them, by our reading of `FEBioMeshSection4::ParsePartListSection`
and `FEBModel::BuildPart` at `e4df3f8`:

- `<PartList name="N">A,B</PartList>` is a name and part names, cut at the commas and trimmed of
  spaces, tabs and line ends (`Mesh.split_part_list`, after `XMLTag::value`).
- FEBio makes of each list a domain list `N` and an element set named `@part_list:N`, prefix
  included, with the elements of the parts in list order, each part once; `Mesh.add_part_list`
  does both. Nothing resolves the prefix: `elem_set` finds the set by plain lookup, as
  `FEMesh::FindElementSet` does, so body loads, log data and the plot file need no code of their
  own, and the bare name does not reach the list. A body load on a list acts on whole parts
  ([dynamics.md](dynamics.md)).
- A `<SurfacePair>` may name `@part_list:N` where a surface is expected. FEBio then makes a surface
  `N`, the boundary of the parts (`FEBModel::Part::FindSurface`, `FEMesh::DomainBoundary`): every
  face no other element has, or only an element outside the list has; a shell is its own one face,
  a truss has none. `Mesh.add_part_list_surfaces` adds it, with FEBio's face numbering
  (`FEElement::GetFace`), so a log request can name it. The writer writes the list only.
- **Not followed:** a name in a list that is not a part. FEBio's source asserts on it, and a build
  without assertions leaves the name out silently, so a body load on the list misses that part,
  or acts on every part when no name is left. The mesh holds what FEBio would
  (`Mesh.unknown_parts`), and the coverage report refuses the model, naming list and name, whether
  or not anything uses the list ([deviations.md](deviations.md), row 8g). An empty name, from a
  comma before the closing line break, is left out as in FEBio; a list left with no part is
  refused.
- **Refused, where FEBio stops reading:** a list defined twice, a list without a name, a reference
  to a list that is not there, a list named by a surface pair before it in the file, and, as a
  surface, a list naming something that is not a part or with no facet.
- **A corner:** where three or more elements share a face, FEBio takes the first neighbor it finds
  at the face's first node; this code the first in mesh order.

Each case was run in FEBio 4.13.0 (`tests/test_part_lists.py`, `tests/test_part_list_surfaces.py`).

**Slicer.** `model_to_vtk` gives one grid with `node_id`, `element_id` and `part` arrays and, for a
result, displacement and stress. `model_from_vtk` makes a model with one material and one part per
cell type, which `write_feb` saves. FEBio's node order for hex8, penta6, tet4, quad4, tri3 and
line2 is VTK's. The VTKHDF file holds the requested plot variables under FEBio's names
([output.md](output.md), section 3.4). The SlicerHeart modules are not written.

**Coverage report.** `python -m febio_warp inspect model.feb` lists every feature by its FEBio name
as implemented, no effect here, not written, or not yet supported (`coverage.py`). One feature not
yet supported and the model is refused, with the list.

## 5. What is deliberately left open

Typed access to features (question 1); FEBio's defaults (question 2); units in a plot file written
from a model; comments in a written `.feb`; line3 edges (`Mesh.edge` refuses them).

**Newton and OpenUSD** would attach to the model layer, which keeps every element type's
connectivity and IDs; this note does not design them. Newton's builder has particles, springs,
edges, triangles and tetrahedra in single precision (questions 3 and 4); OpenUSD's one volumetric
prim is `UsdGeom.TetMesh`.

## 6. Input needed

Each question was checked against the FEBio source (`552138d`), a FEBio run, Newton (`fc9d2db`),
SlicerHeart (`9de69e7`) or the installed Warp.

**For Steve and Jeff (FEBio)**

1. **Records or typed features.** FEBio builds a typed object per feature; the code keeps records
   under FEBio's names, interpreted when the system is built, and with them every suite model input
   writes back equal (section 8). Keep records and add typed access per implemented feature, or
   declare typed features from the start?
2. **Parameter defaults.** FEBio fills omitted parameters from its constructors. We would generate a
   table of defaults by walking `FECoreKernel`'s factory list and each class's parameters. Is there
   an export of that registry? We found none among the options in `FEBioApp.cpp`.

**A request.** FEBio Studio's reader sees in our plot files what it sees in FEBio's (section 7,
"Results in FEBio Studio"); what remains is whether `hex8_neo_hookean_warp.xplt` and
`quad4_shell_neo_hookean_warp.xplt` in `references/single_element/febio_warp/` display as FEBio's
in `references/single_element/febio/` do. Two points from FEBio Studio at `6838094`, our reading:
in `xpltFileReader::Load` (`XPLTLib/xpltFileReader.cpp`, lines 75 and 117) the local `FileStream fs` is still alive when `Close()` closes the same
`FILE`, and its destructor flushes it, a use after free that valgrind shows on every plot file and
that can end the `fbs` process; and `post.ReadPlotFile` (`PyLib/PyFBSPost.cpp`) ignores what `Load` returns, so a file cut
short gives fewer states and no error.

**For the Warp team (Warp and Newton)**

3. **Precision where a model meets Newton.** Model and state here are float64, which the comparison
   with FEBio needs; Newton's are `wp.vec3`, single precision (`particle_q`,
   `newton/_src/sim/model.py`). Cast at the boundary each step, or is there a double path?
4. **Elements Newton does not have:** hex8, wedge, quad4 shells with thickness. Should FEBio-Warp
   run as its own solver (`SolverBase`) and expose only its surface and nodes, or carry the extra
   element data as custom attributes (`ModelBuilder.add_custom_attribute`)?

**For Andras (Slicer and SlicerHeart)**

5. **How SlicerHeart gets the code.** The package installs without Warp, and SlicerHeart installs
   packages on demand (`slicer.util.pip_install` in ValveFemExport). Pip, or a copy of the files?
6. **Units and coordinates.** ImportExportSimulationModel converts LPS to RAS and between unit
   systems; the adapter passes coordinates through, and the model carries the `Module` record with
   its units (`mm-kg-s` in most open inputs). Should a model enter Slicer through
   ImportExportSimulationModel, so conversion stays in one place?
7. **A FEBio model in the scene.** The adapter gives one grid with a `part` array and FEBio IDs.
   How should node sets, surfaces, shell thickness and boundary conditions appear: arrays on one
   model node, a node per part, markups?

**Settled without asking.** The model need not change during a run: the mesh adaptor does that,
and no open application input uses one. The device mesh is plain arrays per block: a `warp.fem`
geometry has one cell type, and the project 152 inputs of the FEBio model repository mix four. The
15 test inputs of FEBioMFEMiFSI (`e50d0ae`) write back equal, the plugin's module and settings
carried as records; for Ryan, no question.

**Reported, no reply needed.** FEBio 4.13.0 plot files from our source build carry uninitialized
bytes in name fields and facet padding, so we compare parsed content. Suite `sh48` and `sh50`
attach shells to solids (`FESSIShellDomain::FindSSI`), which the coverage report refuses.

## 7. How it is tested

Each FEBio reference is from the build it names (the READMEs under `references/`).
Tolerances are in the tests; none needs FEBio, and those that need VTK run with the dev extra.

| Test | What it compares |
| --- | --- |
| `test_io_model.py`, `FebReadWrite`, `NothingDroppedUnseen` | Every `.feb` under `references/` reads with no issue and writes back equal (`Model.equals`); IDs and text kept; what is reported or refused (section 4) |
| `test_io_model.py`, `PlotFiles` | FEBio 4.9 plot files rewritten byte for byte; values against FEBio's log data |
| `test_io_model.py`, `LoadCurves`; `test_load_curve_extend.py`; `test_math_controller.py` | Load controllers against `PointCurve` and FEBio runs |
| `test_io_model.py`, `SingleElement`, `Coverage`, `VtkOutput` | The minimal static path against FEBio; the coverage report; VTKHDF read back in double by `vtkHDFReader`; VTK grid to `.feb` |
| `test_part_lists.py`, `test_part_list_surfaces.py` | Part lists and their surfaces against FEBio runs, and the refused cases |
| `test_febio_studio_plot_files.py` | "Results in FEBio Studio", below |
| `test_model_repository.py` | The project 153 inputs, which name part lists, build; one runs against FEBio (skipped without `FEBIO_MODEL_REPOSITORY`); `Project134` runs `Dilation_Mitral` of project 134 against FEBio develop (GPU, cuDSS) |

**The minimal static path** (`compiled.py`, `analysis/static.py`: hex8 and quad4 shells,
`neo-Hookean`, a static Newton solve) is a test fixture showing the model carries what a run needs;
the run path is [run_path.md](run_path.md).

### Results in FEBio Studio

FEBio Studio's Python module `fbs` reads plot files with the window's reader (`post.ReadPlotFile`,
`xpltFileReader`). `tests/test_febio_studio_plot_files.py` writes the plot file of each input it
lists, from one hex8 to springs, trusses and contact output, loads it and FEBio's file with that
reader, and compares node and element IDs, connectivity, parts, faces, names, surfaces, sets,
states and times, fields and every value `Evaluate` returns. Class, type and format, which `fbs`
does not expose, are compared through our reader. Structure is compared exactly, values at the
test's single-precision tolerance.

- `fbs` is not a package: `tools/build_fbs.sh` builds it (FEBio Studio `6838094` with FEBio
  `32ae206`, both `master`), found through `FEBIO_WARP_FBS_MODULE` or an installed `fbs`; without it
  the tests skip, as in CI. The FEBio team has said it will look into publishing it.
- Since a failed load does not raise, counts are checked against FEBio's file and our reader, and
  tests of the compare show that each kind of damage fails with a message naming it. The load runs
  in a child process with an allocator setting (`tests/studio_support.py`), a stopgap for the
  reader fault of section 6.
- Not covered: several steps, many dynamic states, rigid parts, `.feb` files from `write_feb`.
  Nothing has been opened in the FEBio Studio window or in 3D Slicer: that is a check by a person.

## 8. Standing measurements

Round trips no test repeats: read, `write_feb`, read again, compare with `Model.equals`. Six
suite inputs (`ar08`, `ar09`, `cr04`, `mp06`, `mp07`, `mp08`) come back in another section order.

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| Round trip, FEBio test suite | 538 of 538 model inputs equal, no issues (11 `febio_optimize` files are not models) | TestSuite `986005f` | CPU | Python 3.12, NumPy 2.5 | `c2db2c3`, December 20, 2026 | |
| Round trip, FEBio model repository | 18 of 18 equal, no issues: projects 134 (2), 136 (6), 137 (3), 152 (3), 153 (4) | As downloaded | CPU | Python 3.12, NumPy 2.5 | `c2db2c3`, December 20, 2026 | |

## 9. Decision points

| ID | Decision | Options | Today | Decides | Detail |
| --- | --- | --- | --- | --- | --- |
| M1 | How features are stored | (a) Records, typed access where implemented. (b) Typed classes | (a): every suite input round-trips | Steve, Jeff | Question 1 |
| M2 | Where FEBio's parameter defaults come from | (a) Generated from FEBio's registry. (b) By hand. (c) An existing export | (a), unless (c) exists | Steve | Question 2 |
| M3 | Precision where a model meets Newton | (a) Double here, cast at the boundary. (b) A double path in Newton | (a), working assumption | Warp team | Question 3 |
| M4 | Elements Newton does not have | (a) Own solver, exposing nodes and surfaces. (b) Element data in the Newton model | (a), working assumption | Warp team | Question 4 |
| M5 | How SlicerHeart gets the code | (a) pip. (b) A copy | Open | Andras | Question 5 |
| M6 | Units and coordinates into Slicer | (a) ImportExportSimulationModel. (b) The adapter | (a) | Andras | Question 6 |
| M7 | A FEBio model in the Slicer scene | Arrays on one node, a node per part, markups | Open | Andras | Question 7 |
| M8 | The minimal static path | Corrected to step as FEBio does (iterations to the time step controller, reformation limit) | Closed | Steve, MJ | [run_path.md](run_path.md) |
| M9 | How a suite problem is compared with FEBio | O1 of [output.md](output.md#5-decision-points) | | Steve | |

## 10. Depends on, and what depends on it

Nothing in the package comes before the model. Everything after it reads the model: materials,
contact, the run path, output and the comparison runner.
