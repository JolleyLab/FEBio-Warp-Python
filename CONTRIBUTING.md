# Contributing to FEBio-Warp

FEBio-Warp brings the mechanics of [FEBio](https://github.com/febiosoftware/FEBio) to GPU-accelerated, differentiable code built on [Warp](https://github.com/NVIDIA/warp). It builds on the work of the FEBio team and is meant to be additive to FEBio. FEBio is the reference implementation for the mechanics, and code here is checked against it where a counterpart exists.

Contributions of all kinds are welcome: bug reports, verification cases, documentation, examples, and code. This guide follows the [FEBio contribution conventions](https://github.com/febiosoftware/FEBio/blob/master/CONTRIBUTING.md), with additions adopted from [Warp](https://github.com/NVIDIA/warp/blob/main/CONTRIBUTING.md).

## Contents

- [Before you start](#before-you-start)
- [Project setup](#project-setup)
- [Writing code](#writing-code)
- [Testing](#testing)
- [Branches and commits](#branches-and-commits)
- [Pull requests](#pull-requests)
- [AI-assisted contributions](#ai-assisted-contributions)
- [Licensing and sign-off](#licensing-and-sign-off)

## Before you start

### Reporting issues

Search the existing [issues](https://github.com/JolleyLab/FEBio-Warp-Python/issues) first to see whether the problem is already known.

When you open a new issue, include enough for someone else to reproduce it:

- Operating system and version
- Python version, Warp version, and FEBio-Warp commit
- Device: CPU or CUDA, and for CUDA the GPU model, driver version, and CUDA Toolkit version
- Steps to reproduce, ideally a minimal script or input file
- What you expected and what happened, including the log output
- If the report concerns a discrepancy with FEBio: the FEBio version, the `.feb` input, and the quantity that differs

### Planning a contribution

- Search existing issues and pull requests before starting.
- Report bugs and propose substantial changes in an issue before opening a pull request. Explain what the change addresses and which simulation workflow needs it.
- Code enters `src/febio_warp/` through a pull request and review. A large new section (a new area, an interface, a file format, the solver architecture) starts as a design note in `docs/design/`: a template of the approach with its open decisions, for discussion before and alongside the code. Fixes and small changes need no note; if they change what a note says, update the note in the same pull request. A change that raises, answers or settles a question for reviewers also updates its row in [docs/design/open_questions.md](docs/design/open_questions.md), the one page that lists what is open. Exploratory prototypes are welcome under `pilots/`; see the [README](README.md#contributing).
- Discuss new features with the maintainers first. A new material model, element, or contact formulation should come with a concrete use case and an FEBio reference to verify against.
- An open issue is not an assignment. If you would like to take on an issue someone else filed, ask in the issue first.
- A fix for a bug you found yourself can go straight to a pull request.

## Project setup

See the [README](README.md) for installation:

```bash
git clone git@github.com:<username>/FEBio-Warp-Python.git
cd FEBio-Warp-Python
uv sync --extra dev
```

The project uses [uv](https://docs.astral.sh/uv/) to manage the environment. `uv sync` creates `.venv` from `uv.lock`, and `uv run` runs a command inside it. If uv is not available, a virtual environment with `pip install -e ".[warp]"` works as a fallback.

Python 3.11 or newer is supported, and 3.12 is the tested version, as in Warp (set in `.python-version`). Warp is pinned to an exact version in `pyproject.toml`. Do not change the pin as part of an unrelated pull request. If a change does alter dependencies, commit the updated `uv.lock` with it.

Run the test suite before you start to confirm your environment works:

```bash
uv run -m unittest discover -s tests -v
```

## Writing code

### Style

- Follow PEP 8, with `snake_case` function names and Google-style docstrings.
- Match the style of the file you are editing.
- Pass both `inputs` and `outputs` to `wp.launch()` in any code path that may be differentiated.
- No new required dependencies without discussion. Optional dependencies are considered case by case.

### Naming

Use descriptive names that say what a variable holds. Avoid abbreviations unless they are standard across the field. For example, prefer `face_indices` to `fc_ind` or `fi`.

Short names are acceptable where they match established continuum mechanics and FEBio notation, for example:

- `F`, `C`, `J` for the deformation gradient, right Cauchy-Green tensor, and volume ratio
- `S`, `P`, `sigma` for the second Piola-Kirchhoff, first Piola-Kirchhoff, and Cauchy stress
- `X`, `x`, `u` for reference position, current position, and displacement
- `i`, `j`, `k` for loop and node indices

Reuse existing terminology. When a quantity has a name in FEBio or elsewhere in this code base, use that name or note the correspondence in a comment.

### Comments

Comments should be reasonably verbose. Many readers will be checking the code against FEBio.

- State the formulation being implemented and its source (FEBio source file, FEBio Theory or User Manual section, or paper).
- Link to the relevant FEBio documentation or source where it helps a reader verify the math.
- Note units, reference versus current configuration, and any sign conventions.

### Formatting and linting

[Ruff](https://docs.astral.sh/ruff/) is the linter and formatter for Python code, with settings in `pyproject.toml` that follow Warp. It runs through [pre-commit](https://pre-commit.com/), together with a spelling check and a check that `uv.lock` is current. Run it before you commit:

```bash
uvx pre-commit run --all-files
```

To run the checks automatically on every commit:

```bash
uvx pre-commit install
```

If a commit or push later fails with "`pre-commit` not found", uv's cache was cleaned and the hooks point at a copy that is gone: run `uvx pre-commit install` again.

Some lint findings cannot be fixed automatically and need a manual change. The same checks run on every pull request. Code under `pilots/` and `references/` is excluded.

## Testing

### What to include

- A bug fix should come with a test that reproduces the failure without the fix and passes with it.
- A new feature needs tests for its core behavior and important edge cases.
- Code meant to be differentiable should include a gradient check (for example, `wp.Tape` against finite differences).
- Changes to code that runs on CUDA must be tested on a supported CUDA GPU, even if the problem was found on CPU. Fixes for behavior shared by CPU and CUDA must address both. If you have not done this testing, say so clearly in the pull request description.
- Every test adds to the suite runtime, so favor meaningful tests of real behavior over exhaustive trivial variations.

### Verification against FEBio

Every contribution that changes numerical behavior needs evidence that it is correct. Following FEBio practice, that means example files and a description of the expected outcome.

- Provide the input (a `.feb` file or a script) and reference results. Reference results can be a log file or a data file with partial solution data.
- Code that implements mechanics also found in FEBio (materials, elements, contact, loads, solvers) should be tested against FEBio reference problems. Report the quantity compared, the tolerance, and the FEBio version. The FEBio test suite problems are the preferred reference (for example the `ma*.feb` cases for materials).
- Where no FEBio counterpart exists, use an analytical or manufactured solution, or explain what the change was checked against.
- Agreement with FEBio shows the port is faithful to FEBio. It is not validation against experiment, so describe results accordingly.
- Reference-tier code runs in double precision (`wp.float64`). State the precision used for any comparison.
- Keep reference files small. Large meshes and result files belong in the FEBio model repository or another linked location, not in git.
- Use synthetic or published data only. Never commit patient data or anything derived from it that could identify a patient.

### Writing and running tests

Tests use `unittest` and live in `tests/`.

The tests come in four nested tiers, each including the one before it:

| Tier | What it is for | Where it runs |
| --- | --- | --- |
| `ci` | Is something broken: the repository checks and one to three small tests per area, named in [`tests/unittest_suites.py`](tests/unittest_suites.py) | GitHub Actions, CPU, on every pull request and on `main` |
| `quick` | Working on a change: one representative case per area | A local machine, CPU or GPU |
| `comprehensive` | Before a merge: adds every FEBio suite parameter set, every linear solver on every case and the larger problems | A local machine, CPU and GPU |
| `all` | A specific workflow: adds whole application runs and the slow sweeps | A local machine, mostly a GPU with cuDSS |

```bash
# quick tier on CPU (the default)
uv run tools/run_tests.py

# what GitHub Actions runs
uv run tools/run_tests.py --tier ci

# comprehensive tier, before merging to main, on CPU and on a GPU
uv run tools/run_tests.py --tier comprehensive
uv run tools/run_tests.py --tier comprehensive --device cuda:0

# the tests of some areas only (the areas are in tests/unittest_suites.py)
uv run tools/run_tests.py --tier quick --domain contact --domain rigid

# the names of the tests a run would select, with each one's tier; nothing is run
uv run tools/run_tests.py --tier comprehensive --list

# each test's seconds and outcome, as JSON
uv run tools/run_tests.py --tier all --times times.json

# unittest discovery works as before, with the tier in FEBIO_WARP_TEST_LEVEL
uv run -m unittest discover -s tests -v
FEBIO_WARP_TEST_LEVEL=comprehensive FEBIO_WARP_TEST_DEVICE=cuda:0 uv run -m unittest discover -s tests -v
uv run -m unittest discover -s tests -p 'test_material*.py' -v

# CPU with CUDA hidden, which shows that nothing reaches the GPU
CUDA_VISIBLE_DEVICES= uv run tools/run_tests.py

# with the FEBio test suite problems (skipped without it): a checkout of
# https://github.com/febiosoftware/TestSuite, whose stored values the tests read
FEBIO_TEST_SUITE=/path/to/TestSuite uv run tools/run_tests.py
```

How long a tier takes depends on the machine and on whether Warp's kernel cache is warm. On a workstation with two Xeon sockets (32 threads) and a Tesla P100, with Warp 1.20.0, the tests themselves took, warm: quick about 12 minutes on CPU and 17 on the GPU, comprehensive about 21 and 29, all about 35 and 40. From an empty kernel cache the CPU quick tier took about 31 minutes, most of it compiling kernels. [docs/design/testing.md](docs/design/testing.md) has the measurements.


- `tools/suite_scoreboard.py` is the loop to work in when adding a feature the suite exercises: it runs the coverage report over every solid-module input of the suite, runs the runnable ones on the device named, and compares steps, iterations and the solution norm with the suite's stored values. `--only dy01 sh10` runs a few, `--no-run` gives the coverage alone in seconds, and `--json after.json --compare before.json` lists what a change moved. It is a tool, not a test: the lists in the tests stay the record of what is verified. Its own logic (how a row is classified) is tested in `tests/test_suite_scoreboard.py`. A change to shared code (`assembly`, `analysis`, `solvers`, `io`, `output`) runs it on the CPU with `--compare` against the stored `references/febio_suite/scoreboard_cpu.json` before a merge, and the pull request says what it printed; `--compare` exits with an error when an input that was runnable is refused or one that agreed no longer agrees.

  ```bash
  FEBIO_TEST_SUITE=/path/to/TestSuite uv run tools/suite_scoreboard.py --device cpu
  ```

- `tools/measure_newton.py` runs one input with a chosen Newton strategy, material tangent and linear solver and prints one line of JSON: wall time, steps, iterations, residual evaluations, reformations and, with `--timing`, where the time goes. It is what the tables of [docs/design/linear_solve.md](docs/design/linear_solve.md), section 6, were made with; state the hardware and library versions with any number taken from it.

- `tools/check_tangent.py` runs one input and checks, at its last state, that the tangent the terms assemble is the derivative of the residual, block by block, in a number of residual evaluations that does not grow with the model ([docs/design/sensitivity.md](docs/design/sensitivity.md), section 12). Run it when adding a term or changing a tangent; `--newton` shows how far the tangent Newton uses is from the derivative. `--tape` compares with Warp's differentiation of the residual in place of differences: to round-off, where the term's dependence on the displacements is all in its kernels.

- `tools/compare_with_reference.py` compares a run of an input of the FEBio model repository with its stored reference in `references/model_repository/`, at the last state: the state count and last time, the displacement (largest, root mean square, and at the reference's nodes) and, from the files `run --axial-force` writes, the chord force of each truss part, each as a fraction of the reference's largest. `tests/test_model_repository.py` holds the same measures to its tolerances. It does not compare a reference's `log_data` or medians.

  ```bash
  uv run tools/compare_with_reference.py RUN_FOLDER INPUT.feb references/model_repository/project_153_Parametric_Mitral.json
  ```

- Some tests need something that is not a dependency and are skipped without it, with the reason in the skip count: the FEBio test suite problems need `FEBIO_TEST_SUITE`; the open application inputs of the FEBio model repository, which are not copied here, need `FEBIO_MODEL_REPOSITORY`, a folder that holds `project_153/` and the like with the files as downloaded (`references/model_repository/README.md`); the `cudss` linear solver needs the `gpu` extra on a machine with a GPU (`uv sync --extra dev --extra gpu`: nvmath-python, CuPy and cuDSS at pinned versions, about 4 GB), and so does the `Parametric_Mitral` comparison with FEBio of `tests/test_model_repository.py`, which takes about 2.5 minutes with cuDSS and 18 without, so install the extra before any test run on a GPU; the large shell patches run on a GPU only; the tests that load plot files with FEBio Studio's reader need its `fbs` module, built beside the repository by `tools/build_fbs.sh` and named in `FEBIO_WARP_FBS_MODULE`.
- On a machine with many cores, set `OMP_NUM_THREADS` to a small number (4, say) for CPU runs. The small host solves of the tests are slowed down, not sped up, by a library that starts a thread per core.
- A FEBio reference is made with FEBio built by `tools/build_febio.sh` (see the script for its options). State the FEBio version and commit with every reference, and where a comparison is to FEBio's convergence tolerance and not to round-off, say so in the test.

- Run kernel tests on CPU and, where available, on CUDA. Pass the device explicitly, through `wp.ScopedDevice(device)` or `device=device`, instead of relying on the default device. On a machine with a GPU, Warp's default device is `cuda:0`, so a test that relies on it runs on the GPU even in a CPU run.
- Two environment variables, read in [`tests/support.py`](tests/support.py): `FEBIO_WARP_TEST_DEVICE` names the device (`cpu` by default, `cuda:0` for a GPU), and `FEBIO_WARP_TEST_LEVEL` the tier (`quick` by default, `comprehensive` or `all`). `tools/run_tests.py` sets both from `--tier` and `--device`. The value `full` of earlier versions stops with a message: it is now `comprehensive`.
- A test module that uses Warp starts with `from support import DEVICE, setUpModule, tearDownModule`. While its tests run, `DEVICE` is Warp's current device, and calls that name a device pass `device=DEVICE`. A test that compares CUDA with CPU on purpose names both devices.
- The quick tier is one representative case per area and is what to run while working. The comprehensive tier adds every FEBio suite parameter set, every linear solver on every case and the larger problems. Mark a test that takes more than about 5 seconds on CPU or on a GPU with `@comprehensive_tier("what it adds, and about how long")` from `support`, and keep a fast case of the same check in the quick tier. A test that takes more than about 30 seconds warm, on CPU or on a GPU, or that is a whole application run, takes `@all_tier(...)` instead, again with a faster case of the same check left in a lower tier. For a gradient check, `check_parameter_gradients` takes `parameters` and `entries` to check a few scalars in the quick tier and all of them in a higher one. In a lower run, these tests show in the skip count with that reason.
- Every test file is in at least one area of `DOMAINS` in [`tests/unittest_suites.py`](tests/unittest_suites.py); put a new file there. A test joins the `ci` tier only by being named in `CI` there, and only a quick-tier test may be. `tests/test_suites.py` fails otherwise. Add to `CI` sparingly: a run on `main`, and a pull request run on a runner CPU type with no cache yet, compiles every kernel its tests use, so choose small tests that share kernels with those already listed.
- Before a change is merged to `main`, the comprehensive tier passes for the areas the change reaches (the whole tier for shared code or when unsure), on CPU and, for code that runs on the device, on a GPU, run by the author locally. GitHub Actions runs only the `ci` tier, so state in the pull request on which CPU and which GPU the comprehensive tier passed; nothing else checks it. Run the comprehensive tier on a GPU locally with the `gpu` extra installed (`uv sync --extra dev --extra gpu`). That is the one GPU configuration that is tested: with it the default linear solver of a run (`"auto"`) is cuDSS on a GPU, as it is for a user, and the tests that need cuDSS run (they are skipped without it, because the runs they make are too slow with the CPU solver: the `Parametric_Mitral` comparison with FEBio takes 2.5 minutes with cuDSS and 18 without). A GPU without cuDSS is not a tier of its own; what a run does there (the host solve, with a warning) is covered by tests that hide cuDSS (`tests/test_linear_solvers.py`, `Auto`), and the tests that ask for `"direct"` by name solve on the host on any device. The CPU job of CI installs the `dev` extra alone and downloads none of the CUDA libraries. On a pull request it restores Warp's kernel cache from an earlier run (of that pull request, or the newest run on `main`) and compiles only the kernels whose source changed; runs on `main` start with an empty cache, so a failure on `main` right after a green pull request may come from a stale cache. The `gpu-cu12` extra has the CUDA 12 packages, pinned on their own (an older driver or card; [compatibility](docs/compatibility.md#version-policy)); when the pinned versions of nvmath-python, CuPy or cuDSS change, run `tests/test_linear_solvers.py`, `tests/test_cudss_reuse.py` and `tests/test_valve_closure.py` on any GPU in an environment with it as well (`UV_PROJECT_ENVIRONMENT=/some/other/venv uv sync --extra dev --extra gpu-cu12`). Cards below compute capability 7.5 are not checked per change; [compatibility](docs/compatibility.md#version-policy) gives the last commit checked there. Say in the pull request that the `gpu` extra was installed for the GPU run.
- GPU time in CI is billed, so it is used sparingly. The workflow `gpu (manual)` runs the quick tier on the project's GPU runner and starts only by hand (Actions, "gpu (manual)", "Run workflow", or `gh workflow run gpu.yml`); it never runs on a push or a pull request. Do routine GPU testing, and the comprehensive tier on a GPU, on a workstation with a GPU.
- Library functions take `device=None`, meaning Warp's current device, rather than `device="cpu"`, so that a `wp.ScopedDevice` takes effect.
- To confirm that a run stayed on one device, look for `load on device` in the output: each Warp module load names its device.
- When a test cannot run in an environment (no CUDA device, missing optional dependency), skip it with a `unittest` skip decorator so it shows up in the skip count. Do not leave it out silently.
- Compare arrays with a stated tolerance, and choose the tolerance deliberately. For FEBio comparisons, record where the tolerance came from.
- Do not verify by bitwise agreement. Parallel execution can change the last digits of a sum from run to run, so a float that comes out of an assembly or a solve is compared at a tolerance tied to what is compared (round-off of the operation, or the solver's convergence tolerance), never with exact equality. Iteration and step counts are decisions made at thresholds and can move with those digits: compare them with FEBio's, since they show the path is FEBio's, but give a count an allowance wherever movement was measured or is to be expected (long runs, accumulation on CUDA, counts seen to differ between machines or FEBio builds), sized from what was measured and stated in the test. Keep the sharp check where the arithmetic is deterministic and the check is what proves the feature: integers, index tables, values that are set and not computed, closed-form results of one element, short runs of a few iterations per step.
- Never call `wp.clear_kernel_cache()` or `wp.clear_lto_cache()` from a test. It is unsafe when tests run in parallel.
- Tests that do not depend on a device (parsers, file readers) can be plain test methods.

## Branches and commits

1. Fork the repository and clone your fork. Team members with write access may branch in the main repository.
2. Create a branch named `username/short-description`.
3. Write commits that stand on their own:
   - Imperative mood in the subject line ("Add Ogden material", not "Added").
   - Subject under about 50 characters. Use the body to explain why.
   - Reference issues as `(GH-123)`.
   - Sign off every commit with `git commit --signoff` (or `-s`) to certify the Developer Certificate of Origin.
   - A few logical commits, often one. No fixup or merge commits in the final history. Each commit should pass the tests.

To squash a branch onto the current `main`:

```bash
git fetch https://github.com/JolleyLab/FEBio-Warp-Python.git main
git reset --soft FETCH_HEAD
git commit -s
```

**A branch or a script from before December 1, 2026.** Until that day the package was named with the two words in the other order. The commit that renamed it also changed the pilot package, the environment variables of the tests (now `FEBIO_WARP_TEST_DEVICE`, `FEBIO_WARP_TEST_LEVEL`, `FEBIO_WARP_FBS_MODULE`) and the tag of the restart state file, so a state file written before it is not read. [`tools/rename_to_febio_warp.py`](tools/rename_to_febio_warp.py) makes the same change in any checkout or folder of scripts under git, and can be run again safely. To bring a branch across:

```bash
git merge <the commit before the rename>         # the branch up to date with the old name
python tools/rename_to_febio_warp.py apply       # take the file from main if the branch does not have it
git commit -s -am "Rename the package in this branch"
git merge -X ours <the rename commit>            # this branch already holds the rename and its own lines
python tools/rename_to_febio_warp.py verify
uv sync --extra dev
```

## Pull requests

Review time is limited, and focused changes with thorough validation are easier to review. To keep review efficient and the code base healthy, pull requests should meet these expectations:

- **Keep changes focused.** A pull request should address a single bug fix, feature, or improvement. Keep it small, avoid unrelated edits, and split unrelated changes into separate pull requests.
- **Include a test plan.** Explain how you verified the change and which devices it ran on, in enough detail that a reviewer can reproduce and confirm the result.
- **Link the issue.** If the pull request resolves an issue, include `closes #ISSUE_NUMBER` in the description or commit message.
- **Design notes for large sections, merge often.** When templating a large section or changing structure (interfaces, file formats, solver architecture), propose it in a design note in `docs/design/`, with its decision points, so reviewers can comment before the design settles. Smaller changes go straight to a pull request. Keep pull requests short-lived: merge within days once its tests pass, and do not stack pull requests on each other's branches. A draft pull request is fine for code you want looked at early, but it should not hold the plan.
- **Minimize review cost.** Well-tested, clearly described contributions with a clean commit history are reviewed faster. Contributions that take substantial reviewer effort to verify may be deprioritized or declined.

Open pull requests against `main`.

### Review process

1. When the pull request is ready, a maintainer assigns one or more reviewers. Reviewers are chosen for relevant expertise: FEBio or finite element mechanics, or Warp, GPU, or differentiable programming.
2. The reviewer either accepts the pull request or leaves comments.
3. Address the comments, then ping the reviewer in a comment so the review can continue.
4. Once accepted, the change is merged to `main`.

## AI-assisted contributions

AI-assisted contributions are welcome and are held to the same expectations as any other contribution. The person who opens the pull request is responsible for the changes and must be able to explain their behavior, verification, and known limitations.

## Licensing and sign-off

FEBio-Warp is released under the Apache-2.0 license. FEBio itself is MIT licensed. Code translated from FEBio must keep attribution to the FEBio source it derives from.

Rather than requiring a formal Contributor License Agreement (CLA), we use the [Developer Certificate of Origin](https://developercertificate.org/) to ensure contributors have the right to submit their contributions to this project. Please ensure that all commits have a [sign-off](https://git-scm.com/docs/git-commit#Documentation/git-commit.txt--s) added with an email address that matches the commit author to agree to the DCO terms for each particular contribution.

```bash
git commit --signoff
```

### Developer Certificate of Origin

```text
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```
