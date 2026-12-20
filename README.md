# FEBio-Warp-Python

GPU-accelerated, differentiable finite element mechanics for cardiovascular simulation,
written in Python on [Warp](https://github.com/NVIDIA/warp) and built in concert with the
[FEBio](https://febio.org) team to support the [P3 CHD](https://mussallemchdalliance.org/news/the-mussallem-chd-alliance-introduces-p3-chd-a-new-precision-procedural-planning-collaborative-with-leading-academic-centers-in-chd/) project. The formulations follow FEBio, and differ where another form suits a GPU and gradients better. The architecture is designed
for the GPU and for differentiation, follows the development conventions of Warp, and is
meant to work with [Newton](https://github.com/newton-physics/newton),
[3D Slicer](https://www.slicer.org), [SlicerHeart](https://github.com/SlicerHeart/SlicerHeart) and
[SlicerSimVascular](https://github.com/SimVascular/SlicerSimVascular).

FEBio-Warp is intended to stand next to FEBio, not to replace it. FEBio remains the place for
broad constitutive modeling and general biomechanics. FEBio-Warp targets a focused set of
applications where speed and gradients matter.

## Project status

Early stage, nothing released. Interfaces will change.

- First implementations of every area in the [table below](#design-and-status) are on `main`.
- They agree with FEBio on single elements, small meshes and problems of the FEBio test suite, on CPU and on a GPU.

## Try it

```bash
uv sync --extra dev                                                        # environment with Warp
uv run -m febio_warp inspect references/single_element/hex8_pressure.feb   # what the input needs, and whether it can run
uv run -m febio_warp run references/single_element/hex8_pressure.feb -o hex8_pressure.xplt
uv run examples/run_path/basic_example.py                                  # the run path step by step, with gradients
```

- `inspect` lists every feature of a FEBio input by its FEBio name and says whether FEBio-Warp implements it.
- `run` solves the input and writes a FEBio plot file (`.xplt`) and, where the input asks for them, FEBio's log data files beside it.
- The example prints each stage, compares the result with FEBio, and ends with adjoint gradients.
- On a GPU: add `--device cuda:0` to `run`, or `cuda:0` after the example, and install the `gpu` extra (`uv sync --extra dev --extra gpu`), which brings NVIDIA cuDSS, the linear solver on the device. [Install](#install) has the details.

An existing FEBio input is run as FEBio would run it. A preset of the run chooses otherwise:

| Preset | What it is |
|---|---|
| `--preset febio` | FEBio's value in every area, as on FEBio's develop branch, where methods that proved useful in FEBio-Warp are being built into FEBio. The defaults. |
| `--preset febio_4_13` | The same, with the tangents of mass damping and of the slide-line and the contact potentials as FEBio 4.13.0 has them. Slower and less stable in FEBio-Warp; used only for testing against the stored 4.13.0 references. |
| `--preset febio_warp` | The settings that suit FEBio-Warp where they are not FEBio's. |

The linear solve has presets of its own, beside these (`--linear-preset`); they are listed under
[cuDSS on a GPU](#cudss-on-a-gpu).

`run` prints the settings in use before it starts, and says so in a line of its own when the contact
model is not FEBio's; see
[where this code differs from FEBio](docs/design/deviations.md#0-defaults-and-febios-value-for-each).

A run file (TOML) names an input with its preset, choices, device and solver settings, so that a run is
one command:

```bash
uv run -m febio_warp run examples/tpvr/small_deploy.toml                   # a small TPVR deployment to t = 1.3, a few minutes on a CPU, against FEBio
```

Its keys are `input` (a path relative to the file, or `model_repository:project_<n>/<file>` for a file of
the [FEBio model repository](https://repo.febio.org/modelRepo/UserProjects), found under
`FEBIO_MODEL_REPOSITORY` and checked by `input_sha256`), `preset`, `linear_preset`, `[choices]`, `device`
(`"auto"`: the first GPU, else the CPU), `linear_solver`, `factor_dtype`, `refine`, `output`, and `[control]` (`dtol`, `etol`, `dtmax`, and
`fixed_grid` for the input's step size throughout, `last_step` to end with that step) applied to every
step, and `reference`, a FEBio plot file of the input that the run is compared with at the end; options on
the command line come after it. `src/febio_warp/runfile.py` has the format.

## cuDSS on a GPU

On a GPU the linear solve is [NVIDIA cuDSS](https://developer.nvidia.com/cudss), a sparse direct solver on the
device, installed by the `gpu` extra. A run names its linear solve with a linear preset, beside the preset
above: `--linear-preset NAME`, or `linear_preset` in a run file. None changes the model or the converged
solution, and the run logs which it used.

| Linear preset | What it is | For |
|---|---|---|
| `fp64` | The solve of a run without one: `"auto"` (cuDSS on a GPU where it is installed, SciPy's sparse LU on the CPU), FP64 factors. | Results to report. Runs on a CPU as well. |
| `fp64-lazy` | cuDSS with the analysis kept while every block outside its pattern is zero (`"cudss-lazy"`), on the wider contact pattern (`"neighbours"`), FP64 factors. Exact: the same matrix and the same run. | The same results, faster where contact changes the pattern often. Valve closures with smooth contact ran in 0.76 to 0.87 of the time of `"cudss"`; the open TPVR baseline in 0.43, with 99 analyses for 1,088. |
| `fp32-copy-fp64-refine` | The same with FP32 factors of a copy of the matrix, and one refinement step with an FP64 residual. | Exploration only. 3 to 11 % faster than FP64 on the four applications measured, with the same counts. On a thin-shell tangent of condition about 1e8, a solve with one refinement was 20 % from the FP64 solution. |
| `fp32-copy-fp64-auto` | The same with the refinement repeated until its error estimate is within 1e-6, and FP64 factors for the rest of the run where it stalls. | Exploration only. It guards accuracy; it was not faster than FP64 on the applications measured. |

A setting given by itself comes over the preset: `--linear-solver`, `--contact-pattern`, `--factor-dtype` and
`--refine`, or the same keys in a run file. The other cuDSS methods (`"cudss"`, `"cudss-padded"`,
`"cudss-reuse"`) are asked for with `--linear-solver`.

The settings every cuDSS solve runs with, and when to leave them:

| Setting | Baseline | When to use something else |
|---|---|---|
| cuDSS settings | Pinned at cuDSS 1.0.0's defaults, except the matching, so a solve does not depend on the release installed. | |
| Matching | Off. cuDSS 1.0's own default is `AUTO`. With it off the valve runs took 19 to 23 % less time, with every count unchanged. | `cudss.MATCHING = "AUTO"` for a matrix with a structurally zero diagonal (true Lagrange multipliers), which this package does not build today. |
| Scaling | The matrix is equilibrated before it is factored, which does for small pivots what the matching's scaling did. | |
| Back-solve test | Every solution is tested row by row in FP64, and refined once on the same factors if it needs it; one that still fails is refused, and Newton cuts the step. | |
| Factor precision | FP64, with no refinement step. | `--factor-dtype float32` takes one refinement step by default; `--refine auto` repeats it. For exploration, as above. |
| Deterministic mode | Off, cuDSS's default: two runs can differ in the last digits. | `cudss.DETERMINISTIC = True` for runs that must repeat exactly; it solves one right-hand side at a time. |

These are our measurements and our reading of a library that the cuDSS developers know far better than we do;
corrections are welcome. The detail is in [linear_solve.md](docs/design/linear_solve.md#linear-presets), the
settings measured in [cudss_settings.md](docs/design/cudss_settings.md), and the versions in
[Compatibility and support](docs/compatibility.md).

## Design and status

```mermaid
flowchart TB
    feb([".feb"]):::done --> model["Model and I/O"]:::done
    model --> system
    subgraph system["System on the device"]
        direction TB
        mat["Materials"]:::done
        elem["Solids and shells<br/>hex8, penta6, tet4,<br/>quad4, tri3"]:::done
        line["Trusses, springs,<br/>beams"]:::done
        loads["Loads and<br/>load curves"]:::done
        bcs["Boundary conditions<br/>and constraints"]:::done
        rigid["Rigid bodies"]:::done
        contact["Contact<br/>potential, sliding,<br/>sticky, tied"]:::done
        auglag["Augmented Lagrangian<br/>contact"]:::todo
        joints["Rigid connectors<br/>under load"]:::todo
        mat ~~~ loads ~~~ contact
        elem ~~~ bcs ~~~ auglag
        line ~~~ rigid ~~~ joints
    end
    system --> run
    subgraph run["Run path"]
        direction TB
        steps["Static and dynamic steps<br/>in sequence,<br/>activation by step"]:::done
        newton["Newton or FEBio's<br/>quasi-Newton,<br/>FEBio's line search"]:::done
        linear["Linear solve<br/>iterative, sparse LU,<br/>cuDSS"]:::done
        pre["Preconditioning<br/>for shells"]:::todo
        steps --> newton --> linear
        steps ~~~ pre
    end
    run --> results([".xplt, log data,<br/>VTKHDF"]):::done
    febio["FEBio, same input"] -.->|verification| results
    run -.-> grad["Gradients through<br/>one equilibrium solve"]:::done
    grad -.-> traj["Gradients over the steps<br/>of a dynamic run"]:::done
    traj -.-> hist["Gradients through<br/>material history"]:::done
    classDef done fill:#d8f0e1,stroke:#1a7f47,color:#0b3d20
    classDef todo fill:#f6f6f6,stroke:#8a8a8a,color:#444444,stroke-dasharray:5 4
```

Green boxes are on `main` as first implementations. Dashed boxes are not built.

The areas, with the code and the design note of each. Code folders are under `src/febio_warp/`, except
`tests/` and `references/` at the top of the repository.

| Area | Code | Design note |
|---|---|---|
| Model, input and output | `model/`, `io/`, `output/` | [model.md](docs/design/model.md) |
| Materials | `materials/` | [materials.md](docs/design/materials.md) |
| Elements | `elements/` | [elements.md](docs/design/elements.md) |
| Contact | `contact/` | [contact.md](docs/design/contact.md) |
| Loads | `loads/` | [dynamics.md](docs/design/dynamics.md) |
| Boundary conditions and constraints | `constraints/` | [constraints.md](docs/design/constraints.md) |
| Rigid bodies | `constraints/` | [rigid_bodies.md](docs/design/rigid_bodies.md) |
| Unknowns and assembly | `discretization/`, `assembly/` | [run_path.md](docs/design/run_path.md) |
| Solvers | `solvers/` | [linear_solve.md](docs/design/linear_solve.md) |
| Analysis | `analysis/` | [steps.md](docs/design/steps.md) |
| Sensitivity | `sensitivity/` | [sensitivity.md](docs/design/sensitivity.md) |
| Verification | `tests/`, `references/` | [verification.md](docs/design/verification.md) |

The next table gives the same picture as the diagram, by area. "Built" means code on `main`, tested on CPU and on a
GPU, and compared with FEBio where a counterpart exists. It is a first implementation, not a
settled design. Names are FEBio's; a star marks what FEBio does not have, each listed in
[ahead of FEBio](docs/design/beyond_febio.md). The design note and the code of each area are in the table above; the
[index](docs/design/README.md) has the rest. What is open, and who is asked, is on one page:
[open questions and decisions](docs/design/open_questions.md).

| Area | Built | Next |
|---|---|---|
| Model, input and output | `.feb` and `.xplt`, read and write<br/>FEBio log data files<br/>VTKHDF; mesh exchange with 3D Slicer<br/>Coverage report (`inspect`)<br/>Registry of FEBio plot variables<br/>Rigid body and connector data; contact traction<br/>State file for a restart | Results streamed to the writer<br/>Contact force |
| Materials | Neo-Hookean, isotropic elastic, isotropic Lee-Sacks<br/>HGO, Ogden, Fung orthotropic, Mooney-Rivlin, Veronda-Westmann, Arruda-Boyce, Yeoh<br/>Fibers, transversely isotropic Mooney-Rivlin, solid mixtures<br/>Prestrain, with FEBio's two prestrain constraints<br/>Viscoelastic (history at the integration points)<br/>Material axes and fibers per material or per element<br/>Spring and truss laws, spring force as a `math` function; Ogden truss\*<br/>Uniaxial superelastic law on trusses and beams\*<br/>Effective-modulus nitinol | Redesign after review<br/>Superelastic nitinol on solids<br/>Fiber distributions<br/>A mixture's axes per element<br/>Uncoupled viscoelasticity<br/>History on tet4 |
| Elements | hex8, penta6, tet4 solids<br/>Three-field solid (hex8, penta6; penalty form)<br/>quad4 and tri3 shells<br/>Trusses: regular, tension-only\*, smooth tension-only\*<br/>Springs<br/>`linear-beam` (line2, line3)<br/>`invariant-beam`\*: two nodes, with gradients<br/>Fiber-integrated beam sections\* | Augmented Lagrangian of the three-field solid |
| Contact | `contact potential`: FEBio develop's law by default (reference weights, FEBio's `95d1998a`), FEBio 4.13.0's as `contact="febio-4.13"`; a smooth form\*<br/>`edge-to-surface contact potential`: the same two laws (FEBio's `a2a2bdac`); a smooth form with a wire radius\*<br/>`edge-to-surface sliding`\* (penalty, for beams)<br/>`edge-to-surface sliding contact`: FEBio's (nodes of an edge on tri3 and quad4 facets)<br/>`sliding-elastic`: against a rigid target with tension; between two deformable bodies, with friction<br/>`sticky` (penalty and augmented Lagrangian), `tied-node-on-facet`, `tied-elastic`<br/>Smooth contact measures for objectives<br/>Count of intersecting facet pairs | Augmented Lagrangian forms (all but `sticky` are penalty forms)<br/>Step cut on a facet crossing<br/>`sliding-elastic` declared in a later step<br/>`node_reloc` of the tied interface |
| Loads | Follower pressure (quad4 and tri3 facets), also from a surface map or a math expression<br/>Traction<br/>Nodal loads<br/>Constant body force<br/>Mass damping<br/>Load curves, with FEBio's four extend modes; on mass damping `C`, contact `kc` and chord stiffness | A body force that varies in space |
| Boundary conditions and constraints | Fixed and prescribed displacements, also per node from a map<br/>`normal displacement`, `prescribed deformation`<br/>`linear constraint` (boundary condition, by elimination)<br/>Linear constraint set, `node distance` (penalty or augmented Lagrangian)<br/>`slide-line`<br/>`rigid_wall` (penalty)<br/>`rigid cylinder`\* (a crimping tool; its radius on a load curve) | Lagrange multipliers as unknowns (`LAGMULT`)<br/>Augmented Lagrangian of the rigid wall |
| Rigid bodies | Fixed or moved by the input (`rigid_fixed`, `rigid_displacement`, `rigid_rotation`)<br/>Solved for where the input leaves components open, static and dynamic, both in one run<br/>`rigid_force` (`LOAD`, `TARGET`, `FOLLOW`, `relative`), `rigid_moment` (`LOAD`, `TARGET`, `relative`)<br/>Initial velocities<br/>Nodes tied by `rigid`, also declared in a step<br/>Bodies of shell parts (tri3, quad4), alone or with solid parts<br/>Revolute joint with a prescribed rotation<br/>Sticky contact on a rigid body | Connectors under load<br/>`alpha_f` below 1<br/>Clamped shell nodes |
| Unknowns and assembly | Unknowns by (node, variable)<br/>Full assembly into a block sparse matrix with a fixed pattern<br/>Dependent entries, eliminated after assembly | [How a new term enters the system](docs/design/open_questions.md#4-decisions-for-reviewers)<br/>Timing on a GPU at application size |
| Solvers | The strategy the input asks for, as FEBio runs it: BFGS, Broyden, full or modified Newton<br/>FEBio's line search<br/>Augmentation loop<br/>CG, BiCGSTAB, GMRES on the device<br/>Sparse LU on the host<br/>cuDSS on the device (the default on a GPU), with reused factors | Preconditioning for shells<br/>Transpose solve from cuDSS factors |
| Analysis | Static and implicit dynamic steps<br/>FEBio's automatic time stepper<br/>Every `alpha_f` that FEBio's `rhoi` and `alpha` give<br/>Several steps in sequence, with activation by step<br/>Restart from a state<br/>Initial velocities (`velocity`, `shell velocity`) | The `prestrain` initial condition |
| Sensitivity | Adjoint through one equilibrium solve<br/>Reverse sweep over the steps of a dynamic run<br/>Through self-contact, step boundaries, material history, tied and sticky anchors<br/>Forward sensitivities, all directions solved together<br/>Fits with the Jacobian (Levenberg-Marquardt) | Contact radii and exponent<br/>Mass<br/>Rigid bodies with unknowns; linear constraints by elimination<br/>A static step after a dynamic one; `alpha_f` = 1/2 |
| Verification | FEBio references: material points, single elements, small meshes, small problems<br/>FEBio test suite problems<br/>Open mitral valve inputs (spring chordae, truss chordae)<br/>Test tiers `ci`, `quick`, `comprehensive` and `all`, by area, on CPU and GPU ([testing](docs/design/testing.md)) | Field comparison against a pinned FEBio build<br/>The open TPVR inputs as tests (the open clip input `Dilation_Mitral.feb` is held against FEBio develop, in the all tier on a GPU) |

Where to read more:

- [Design overview](docs/design/overview.md): how the pieces fit, and where the design follows FEBio and where it differs. Start here.
- [Open questions and decisions](docs/design/open_questions.md): what is open and who is asked.
- [Where this code differs from FEBio](docs/design/deviations.md) and [ahead of FEBio](docs/design/beyond_febio.md).
- [Remaining areas](docs/design/remaining_areas.md): what still stands between the code and the applications.
- [All design notes](docs/design/README.md), each with a flow diagram and its decision points.

Testing uses the [FEBio test suite](https://github.com/febiosoftware/TestSuite) first, then the
open models in the [FEBio model repository](https://repo.febio.org/modelRepo/UserProjects) user
projects, with small generated inputs only where neither has a case that fits.

### Relation to FEBio's structure

The package layout under `src/febio_warp/` follows FEBio's separation of concerns.

| FEBio-Warp | FEBio counterpart |
|---|---|
| `mesh/`, `discretization/` | FECore mesh, degrees of freedom, element traits |
| `elements/` | FEBioMech domains |
| `materials/` | FEBioMech materials |
| `loads/`, `constraints/`, `contact/` | FEBioMech loads, constraints and contact interfaces |
| `assembly/`, `solvers/` | FECore solver interfaces, NumCore linear solvers |
| `analysis/` | FECore analysis steps |
| `io/` | FEBioXML, FEBioPlot |
| `output/` | FEBioMech plot and log data classes (`FEBioMechPlot`, `FEBioMechData`) |
| `sensitivity/` | Added here |

## Contributing

Large new sections start as a design note in [`docs/design/`](docs/design/README.md): a template
of the approach and its open decisions, for discussion before and alongside the code. Exploratory
work is welcome and belongs in `pilots/` until it has been designed, reviewed and verified against
FEBio. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Pilot work

The initial prototypes were contributed by [@aslanseda9](https://github.com/aslanseda9): an
explicit membrane patch solver, Lee-Sacks and neo-Hookean material-point functions, and a solid
elasticity check built on `warp.fem`. They were written to explore the approach, not as verified
implementations, and each one lists what it does and does not establish. They remain available
and runnable in [`pilots/`](pilots/README.md) and at the
[`pilot-2026-11`](https://github.com/JolleyLab/FEBio-Warp-Python/tree/pilot-2026-11) tag. They are not maintained and are not a dependency
of the package.

The FEBio inputs and results assembled during the pilot phase are kept in `references/febio/`.
They will be reviewed for inclusion in the verification harness and should not be read as
verified benchmarks until then.

## Install

The project uses [uv](https://docs.astral.sh/uv/) for environments and
[Ruff](https://docs.astral.sh/ruff/) for linting and formatting, as Warp does.

```bash
uv sync --extra dev                                                      # CPU; add --extra gpu on a machine with a GPU
uv run tools/run_tests.py                                                # quick tier, CPU
uv run tools/run_tests.py --device cuda:0                                # the same on a GPU
uv run tools/run_tests.py --tier comprehensive                           # before merging, CPU and GPU
uv run tools/run_tests.py --tier ci                                      # what GitHub Actions runs
```

The tests run on CPU or on a GPU and come in four tiers (`ci`, `quick`, `comprehensive`, `all`), and can be run by area; [CONTRIBUTING](CONTRIBUTING.md#writing-and-running-tests)
has the details, with formatting and the pre-commit hooks.

`uv sync` creates `.venv` with the versions recorded in `uv.lock`. The `dev` extra installs
everything the tests use on the CPU, including Warp. The ways to install the package:

| Install | What it brings | For |
| --- | --- | --- |
| `pip install -e .` | NumPy only | The model and the FEBio file readers and writers (`febio_warp.model`, `febio_warp.io`), also inside 3D Slicer |
| `pip install -e ".[warp]"`, `uv sync --extra warp` | Warp and SciPy | Compiling and running a model on the CPU |
| `pip install -e ".[gpu]"`, `uv sync --extra gpu` | The same, and NVIDIA cuDSS through nvmath-python and CuPy (about 4 GB of CUDA 13 libraries; Linux and Windows) | Running a model on a GPU |
| `pip install -e ".[gpu-cu12]"`, `uv sync --extra gpu-cu12` | The CUDA 12 libraries, at the same releases; older cards last checked December 13, 2026 | An older driver or card, or a comparison with one; one of the two per environment |

The default linear solver of a run (`"auto"`) is the direct solve that suits the device: cuDSS on
a GPU, SciPy's sparse LU on the CPU.

The `gpu` extra needs a GPU of compute capability 7.5 or newer and NVIDIA driver 580 or later, as
Warp's wheel on PyPI does. Since December 13, 2026 it installs the CUDA 13 libraries (until then
`gpu-cu13`); the CUDA 12 ones are `gpu-cu12`. For an older GPU, such as a P100, see
[Compatibility and support](docs/compatibility.md): the CUDA 12 libraries with Warp's `+cu12` wheel.
The page also lists the libraries, how their versions are chosen, and the environment variables
the code reads.

Python 3.11 or later; 3.12 is the tested version and the one uv selects from
`.python-version`. Warp is pinned to 1.20.1; see the
[Warp installation guide](https://nvidia.github.io/warp/v1.20/user_guide/installation.html).

## Acknowledgments

FEBio-Warp builds on the formulations, documentation and test suites of
[FEBio](https://github.com/febiosoftware/FEBio), developed at the University of Utah, and on
[Warp](https://github.com/NVIDIA/warp).

## License

FEBio-Warp-Python is released under the [Apache License 2.0](LICENSE), the same license as
[Warp](https://github.com/NVIDIA/warp). Contributions are accepted under the same terms.

[FEBio](https://github.com/febiosoftware/FEBio) is distributed separately under the MIT license.
Material in this repository that derives from FEBio, including the reference inputs under
`references/febio/`, keeps its attribution to the FEBio project.
