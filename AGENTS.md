# FEBio-Warp Development Guidelines

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [README](README.md) before changing code. This file holds the workflow instructions for coding agents. CONTRIBUTING.md is project policy, changed only with the maintainer's approval; testing detail is in [docs/design/testing.md](docs/design/testing.md#8-how-much-to-run-and-when), section 8, and [tests/README.md](tests/README.md). The layout follows the `AGENTS.md` files in [Warp](https://github.com/NVIDIA/warp/blob/main/AGENTS.md) and [Newton](https://github.com/newton-physics/newton/blob/main/AGENTS.md).

Workflows that repeat are skills in `.agents/skills/`.

## Environment and tooling

- Use `uv` for all commands. Prefer `uv run` to run Python (`uv run script.py`, `uv run -m module_name`), or activate `.venv` first. Do not use the system Python directly. Fall back to `venv` and `pip` only if `uv` is unavailable.
  - Set up: `uv sync --extra dev`
  - With additional packages: `uv run --with rich script.py`
- Lint and format with Ruff through pre-commit: `uvx pre-commit run --files <files>` for changed files, or `uvx pre-commit run -a` for all files. Do not use or add Black, isort or flake8.
- Let uv take the Python version from `.python-version`.
- If a change alters dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock` with it. Do not change the Warp pin as part of an unrelated change.
- Never use `python -c "..."` to run temporary scripts that define `@wp.kernel` functions. Always write to a `.py` file, because Warp's code generation calls `inspect.getsourcelines()`, which fails for code that is not in a file.
- The package, the tools and the tests also run on Windows, so in any code, not only in tests:
  - Name the encoding of every text file opened, read or written (`open(..., encoding="utf-8")`, `read_text(encoding="utf-8")`, `write_text(..., encoding="utf-8")`). The default there is the computer's code page, which lacks characters our own output has (the arrow of the "linear preset" line), and a run ends with `UnicodeEncodeError`.
  - Write a path into a run file, or any text that is parsed again, with `Path.as_posix()`, never through an f-string of the path itself: a backslash is an escape in a TOML string.
  - Do not assume `fork`, `fcntl`, `SIGALRM`, `/tmp` or `.venv/bin/python` (there `.venv\Scripts\python.exe`). The rest is in `tests/README.md`, "Writing a test".
- Pin GitHub Actions to commit hashes, not tags, and add a comment with the corresponding tag.
- Tooling follows Warp. Do not change the Python version, the Ruff or uv versions, the line length or the lint rules on their own; see [docs/WARP_ALIGNMENT.md](docs/WARP_ALIGNMENT.md) for what is tracked and how an update is applied. `uv run tools/check_warp_alignment.py` reports the current differences.

## Where code goes

- `src/febio_warp/` holds designed and reviewed code. Code enters it through a pull request and review. A large new section or a change of structure starts as a design note in `docs/design/`, for discussion; fixes and small changes need no note, but update a note they make out of date. A note says what the code does now and is edited in place, not appended to; the form is in [docs/design/README.md](docs/design/README.md#the-form-of-a-note).
- `pilots/` holds the initial prototypes. They are not maintained, are excluded from linting, and are not a starting point for new work. Do not import from `pilots/` in the package or its tests.
- `references/` holds FEBio inputs and results. Do not reformat or edit these files.
- The targets for new work are FEBio's own test suite and the open models in the FEBio model repository, not the pilot data.
- `findings/` holds one record per result that informed a decision (a setting, a default, a design choice or a rejected option); the rule is in [findings/README.md](findings/README.md).
- `README.md` keeps its form, and a change of code updates its rows in place; do not add a section or a column without a maintainer's word. The preset table under "Try it" says in a line what each preset is. "Linear solve" is a summary without a table: which solver a run uses, which linear presets are for results and gradients and which for exploration, and the links. The table of linear presets (a line per cell), the steps of a solve and the detail of each approach are in [docs/linear_solvers.md](docs/linear_solvers.md), and the reasons in the design note. The status table under "Design and status" has three columns: Area (the name alone, no link or folder), Built (a short list by FEBio's names, of what is on `main` and tested) and Design note. It has no column of plans: what is not built is what `inspect` reports, and plans go in issues or a note's decision points. The diagram's dashed boxes name only what the code still refuses. Detail belongs in a design note and a result in `findings/`, not in the README.

## Mechanics conventions

- FEBio is the reference for the mechanics. When implementing something FEBio has, read the FEBio source and follow its formulation, input names and output definitions. Build the internals for Warp (GPU execution and differentiation). Source readings and new references are from the pinned commit of FEBio develop, built with MKL Pardiso; 4.13.0 is only for `--preset febio_4_13` and its references ([verification.md](docs/design/verification.md#4-references-and-what-febio-writes-by-our-reading), section 4).
- Work that goes past FEBio (a material type, argument, output or solver feature) gets one row in [docs/design/beyond_febio.md](docs/design/beyond_febio.md) in the same commit: what it is, how it is asked for, how it reduces to FEBio, and the test that holds it there; `tests/test_beyond_febio.py` fails without it; do not silence it, write the row. A difference from FEBio in what both have gets a row in [docs/design/deviations.md](docs/design/deviations.md). A change to code a row describes updates the row, or removes it when FEBio now does the same. FEBio's behavior stays one value and the default. A question for the FEBio developers goes in [docs/design/open_questions.md](docs/design/open_questions.md). Nothing of our own naming goes into a FEBio plot or log file.
- FEBio can have bugs (row 5a of `deviations.md` was one). Agreement shows a faithful port, not correct mechanics: where it is cheap, a new piece also has a check that does not depend on FEBio (`.agents/skills/port-febio-feature/SKILL.md`, step 5). A disagreement is most often ours: check our reading and code, then FEBio develop, then such a check.
  - If FEBio still looks wrong, a second, independent review gets a small input, the source file and commit, and the check, and tries to explain it as intended. If both find the error is ours, fix or drop it; otherwise a maintainer decides whether it goes to the FEBio developers (the skill's step 8).
  - A corrected form may be a named option where an application needs it; only a maintainer changes a default. Never take a gradient silently through a piece known to be wrong: refuse it, or say so.
- Kernels, residuals and the convergence tests are `wp.float64`; the `wp.Mesh` queries of the contact searches take FP32 positions. Otherwise FP32 is only a cuDSS factor option (the `fp32-*` linear presets), for exploration; it never changes the model, and gradients refuse it.
- Comments are descriptive: they let a FEBio developer check the code. The module header gives the formulation, its source (FEBio file at the pinned commit, manual section or paper) and the differences from FEBio. A kernel or long function says which equation or FEBio method it computes, and the configuration, sign and units where they could be misread. No history, status or run results. `tests/test_doc_budget.py` holds what can be tested.
- Documentation budget. A change writes at most: one register row (120 words, naming its test); edits in place to a design note, within its cap; one finding (400 words), only when a measurement set a default or rejected an option; the commit body for everything else. A number lives in the test that asserts it. `tests/test_doc_budget.py` holds these limits. When it fails, cut or move text; never raise a limit, add a list entry, split a row or reword to get past it.
- Pass both `inputs` and `outputs` to `wp.launch()` in any code path that may be differentiated.
- Write "Warp", not "NVIDIA Warp", in documents and comments. Capitalize proper names in docstrings and error messages (NumPy, Warp, FEBio).
- Never commit patient data or anything derived from it that could identify a patient.

## Tests

Always use `unittest`, not pytest.

```bash
uv run tools/run_tests.py                                     # quick tier, CPU
uv run tools/run_tests.py --tier ci                           # what GitHub Actions runs
uv run tools/run_tests.py --tier comprehensive --require-data # before a merge; add --domain for the touched areas, and --device cuda:0
uv run tools/run_tests.py --tier comprehensive --require-data --devices cpu,cuda:0,cuda:1 --balance times.json   # a whole round, one command
uv run tools/run_tests.py --tier quick --domain contact       # one area (areas: tests/unittest_suites.py)
uv run -m unittest discover -s tests -p 'test_material*.py' -v   # a subset; FEBIO_WARP_TEST_LEVEL names the tier
```

- Test modules that use Warp import `DEVICE`, `setUpModule` and `tearDownModule` from `tests/support.py`; tests over about 5 s carry `@comprehensive_tier(...)`, and over about 30 s warm or whole application runs `@all_tier(...)`, each with a fast case of the same check kept in a lower tier. A new test file goes into an area of `DOMAINS` in `tests/unittest_suites.py`; a test is in the `ci` tier only if `CI` there names it. `tests/test_suites.py` checks both. See `tests/README.md`.
- Run the GPU comprehensive tier locally with the `gpu` extra installed (`uv sync --extra dev --extra gpu`; see `tests/README.md`, "GPU runs"): tests that are too slow without cuDSS are skipped without it. The `gpu (manual)` workflow uses a billed runner: never start it unless explicitly asked.
- Verify that a regression test fails without the fix before committing.
- Code that implements mechanics also found in FEBio is tested against an FEBio reference from the same input. Record the quantity compared, the tolerance and the FEBio version.
- Code meant to be differentiable includes a gradient check (for example `wp.Tape` against finite differences). A reverse pass applies each term under the same conditions as the forward code it differentiates (step type, start time, restart from a saved State).
- Use `np.testing.assert_allclose()` instead of `np.allclose()` so failures report the difference.
- A test does not check a hash of an input tracked in this repository. A checksum is for a file from outside it, and for a text file ignores line endings (`febio_warp.runfile.matches_sha256`).
- Skip tests that cannot run in an environment (no CUDA device, missing optional dependency) with a `unittest` skip decorator. Do not leave them out silently.
- Never call `wp.clear_kernel_cache()` or `wp.clear_lto_cache()` in test files.
- Avoid timing-based assertions. They are unreliable on shared CI runners.
- A restart or retry comparison on a GPU needs both deterministic modes (Warp's and cuDSS's), and the cuDSS solvers dropped at the State (restart) or at the attempt that fails (retry); without them, compare only inputs with one end state ([docs/design/restart.md](docs/design/restart.md#13-standing-tests-findings-and-the-gpu-rule), section 13).
- The tests also run on Windows: the rules for that are in `tests/README.md`, "Writing a test".
- State plainly in the pull request what was and was not run, including whether a GPU was used.

### How much to run

The rule, its reasons and the measurements are in [docs/design/testing.md](docs/design/testing.md#8-how-much-to-run-and-when), section 8. In short:

1. **While working**: `--tier quick --domain <area>`, and the test files being changed, by name. Not the comprehensive tier.
2. **After a review fix**: the named files and the touched area again. Nothing wider unless the fix reaches shared code.
3. **Once, at the final commit**: `--tier comprehensive --domain <areas>` on CPU, and on a GPU for code that runs on the device; `--tier ci`; pre-commit.
4. **Shared code** (`assembly`, `analysis`, `solvers`, `io`, `output`, `tests/support.py`, `tools/run_tests.py`, a dependency pin), **or when unsure**: at step 3, the whole comprehensive tier on CPU and on a GPU (one command on a workstation with two GPUs: `--tier comprehensive --require-data --devices cpu,cuda:0,cuda:1`, with `--balance` and a `--times` file of an earlier round), and the suite scoreboard compare on the device the change reaches.
5. **Documents, comments or tests only**: pre-commit and `ci`, and a changed test file by name on the devices it runs on.
6. **Before the merge**: the branch contains the present `main`, and `lint` and `cpu` are green at that commit. Actions tests a pull request against `main` as it was at the last push; Git reports no conflict when a default or a signature changed under a caller. Rebase onto `main` or merge it in (signed off), and read the titles of what came in for a newer form of anything the branch uses. If only documents or tests of other areas came in, the Actions run on the push is enough; otherwise run `--tier comprehensive --domain <the branch's areas>` again, on a GPU for device code. `tools/merge_pr.sh NUMBER` merges, and refuses otherwise. The pull request says "main at `<commit>`" with the run's header line.

When a sweep of the small inputs is the evidence (a solver setting, a retry rule, a pin), use `tools/ab_sweep.py`: `run` each arm with `--devices cuda:0,cuda:1`, then `compare A B --repeats 2`; not a script written for the change.

Before starting a comprehensive run, answer three questions. If one answer is no, run less:

- Is this the final commit, or has shared code changed since the last whole run passed?
- Does the change reach every area selected, and the GPU if one is selected?
- Is the optional data there (the FEBio test suite, the model repository, cuDSS on a GPU), so that the run counts?

Repeat a test only if it failed. Make a sweep, a probe or a timing once per series of pull requests, and again only for the change that alters what it measures. In the pull request, give the header line of each run that counts. Before adding a test, check that no test already makes the same check (section 7 of the note), and put its measured warm time in its decorator.

## Docstrings

Follow Google-style docstrings. Document `__init__` parameters in the class docstring, and do not repeat default values from signatures.

## Commits and pull requests

- Create a feature branch named `username/short-description` before committing. Do not commit to `main` unless a maintainer asks for it.
- Use imperative mood in commit messages ("Fix X", not "Fixed X"), with a subject of about 50 characters. The body explains why.
- Always use `git commit --signoff` (or `-s`) to add a `Signed-off-by` line (DCO).
- Run `uvx pre-commit run -a` and the `ci` tier before committing.
- When opening a pull request, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- For a large section, plan in a design note under `docs/design/`, not in a long-lived draft pull request. Keep pull requests short-lived and do not stack them.
- Never push, open a pull request, or set, change or clear reviewers or assignees unless explicitly asked.
