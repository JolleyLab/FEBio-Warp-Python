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

- Search existing issues and pull requests before starting. Report bugs and propose substantial changes in an issue first, saying what the change addresses and which simulation workflow needs it.
- Code enters `src/febio_warp/` through a pull request and review. A large new section (a new area, an interface, a file format, the solver architecture) starts as a design note in `docs/design/`, with its open decisions, for discussion before and alongside the code. Fixes and small changes need no note, but update a note they make out of date in the same pull request. A change that raises, answers or settles a question for reviewers updates its row in [docs/design/open_questions.md](docs/design/open_questions.md). Exploratory prototypes are welcome under `pilots/`; see the [README](README.md#contributing).
- A new material model, element or contact formulation comes with a concrete use case and an FEBio reference to verify against.
- An open issue is not an assignment. If you would like to take on an issue someone else filed, ask in the issue first.
- A fix for a bug you found yourself can go straight to a pull request.

## Project setup

Install as the [README](README.md#install) describes (`uv sync --extra dev`, with `--extra gpu` on a machine with a GPU). The supported Python, GPU, driver and library versions, and how they are chosen, are in [docs/compatibility.md](docs/compatibility.md). Dependencies are pinned to exact versions in `pyproject.toml`: do not move a pin as part of an unrelated pull request, and commit the updated `uv.lock` with any change of dependencies. Run the quick tier before you start, to confirm that the environment works ([tests/README.md](tests/README.md)).

## Writing code

### Style

- Follow PEP 8, with `snake_case` function names and Google-style docstrings.
- Match the style of the file you are editing.
- Pass both `inputs` and `outputs` to `wp.launch()` in any code path that may be differentiated.
- Library functions take `device=None`, meaning Warp's current device, rather than `device="cpu"`, so that a `wp.ScopedDevice` takes effect.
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

[Ruff](https://docs.astral.sh/ruff/) lints and formats Python code, with settings in `pyproject.toml` that follow Warp. It runs through [pre-commit](https://pre-commit.com/) with a spelling check and a check that `uv.lock` is current, on every pull request, and on every commit after `uvx pre-commit install`. Run it before you commit, and fix by hand what it cannot fix:

```bash
uvx pre-commit run --all-files
```

If a hook later fails with "`pre-commit` not found", run `uvx pre-commit install` again. Code under `pilots/` and `references/` is excluded.

## Testing

### What to include

- A bug fix should come with a test that reproduces the failure without the fix and passes with it.
- A new feature needs tests for its core behavior and important edge cases.
- Code meant to be differentiable should include a gradient check (for example, `wp.Tape` against finite differences).
- Changes to code that runs on CUDA must be tested on a supported CUDA GPU, even if the problem was found on CPU. Fixes for behavior shared by CPU and CUDA must address both. If you have not done this testing, say so clearly in the pull request description.
- Every test adds to the suite runtime, so favor meaningful tests of real behavior over exhaustive trivial variations.

### Verification against FEBio

Every contribution that changes numerical behavior needs evidence that it is correct. Following FEBio practice, that means example files and a description of the expected outcome.

- Provide the input (a `.feb` file or a script) and reference results: a log file or a data file with partial solution data.
- Code that implements mechanics also found in FEBio (materials, elements, contact, loads, solvers) should be tested against FEBio reference problems. The FEBio test suite problems are the preferred reference (for example the `ma*.feb` cases for materials).
- Where no FEBio counterpart exists, use an analytical or manufactured solution, or explain what the change was checked against.
- Agreement with FEBio shows the port is faithful to FEBio. It is not validation against experiment, so describe results accordingly.
- Reference-tier code runs in double precision (`wp.float64`). State the precision used for any comparison.
- Keep reference files small. Large meshes and result files belong in the FEBio model repository or another linked location, not in git.
- Use synthetic or published data only. Never commit patient data or anything derived from it that could identify a patient.
- Report the quantity compared and the tolerance, chosen deliberately, with where it came from; state the FEBio version and commit of every reference (FEBio built by `tools/build_febio.sh`), and say in the test when a comparison is to FEBio's convergence tolerance and not to round-off.
- Do not verify by bitwise agreement. Parallel execution can change the last digits of a sum from run to run, so a float from an assembly or a solve is compared at a tolerance tied to what is compared (round-off of the operation, or the solver's convergence tolerance), never with exact equality. Iteration and step counts are decisions made at thresholds and can move with those digits: compare them with FEBio's, since they show the path is FEBio's, but give a count an allowance wherever movement was measured or is expected (long runs, accumulation on CUDA, counts that differ between machines or FEBio builds), sized from what was measured and stated in the test. Keep the sharp check where the arithmetic is deterministic and the check is what proves the feature: integers, index tables, values that are set and not computed, closed-form results of one element, short runs of a few iterations per step.

### Running the tests

Tests run on the CPU and, for code that runs on the device, on a GPU before a merge. How much to run, and what the pull request states, is in [docs/design/testing.md](docs/design/testing.md#8-how-much-to-run-and-when), section 8. The commands, the test tiers and how to write a test are in [tests/README.md](tests/README.md).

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

## Pull requests

Review time is limited, and focused, well-verified changes are easier to review. Pull requests should meet these expectations:

- **Keep changes focused.** A pull request should address a single bug fix, feature, or improvement. Keep it small, avoid unrelated edits, and split unrelated changes into separate pull requests.
- **Include a test plan.** Explain how you verified the change and which devices it ran on, in enough detail that a reviewer can reproduce and confirm the result.
- **Link the issue.** If the pull request resolves an issue, include `closes #ISSUE_NUMBER` in the description or commit message.
- **Merge often.** Keep pull requests short-lived: merge within days once the tests pass, and do not stack pull requests on each other's branches. A draft pull request is fine for code you want looked at early, but the plan of a large section is a design note, not a draft.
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

Instead of a Contributor License Agreement, the project uses the [Developer Certificate of Origin](https://developercertificate.org/) (DCO). Every commit carries a [sign-off](https://git-scm.com/docs/git-commit#Documentation/git-commit.txt--s) with an email address that matches the commit author, which agrees to the DCO for that contribution.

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
