# Running and writing the tests

How to run the tests and what a new test needs. The policy is in [CONTRIBUTING.md](../CONTRIBUTING.md#testing); how much to run for a change, and what the pull request states, is [docs/design/testing.md](../docs/design/testing.md#8-how-much-to-run-and-when), section 8.

## Tiers

Tests use `unittest`. The tiers are nested, each including the one before it:

| Tier | What it is for | Where it runs |
| --- | --- | --- |
| `ci` | Is something broken: the repository checks and one to three small tests per area, named in `CI` of [`unittest_suites.py`](unittest_suites.py) | GitHub Actions, CPU, on every pull request and on `main` |
| `quick` | Working on a change: one representative case per area | A local machine, CPU or GPU |
| `comprehensive` | Before a merge: adds every FEBio suite parameter set, every linear solver on every case and the larger problems | A local machine, CPU and GPU |
| `all` | A specific workflow: adds whole application runs and the slow sweeps | A local machine, mostly a GPU with cuDSS |

How long each takes, warm and cold, is in [docs/design/testing.md](../docs/design/testing.md#3-measurements), sections 3 and 8.

## Commands

```bash
uv run tools/run_tests.py                                        # quick tier on CPU
uv run tools/run_tests.py --tier ci                              # what GitHub Actions runs
uv run tools/run_tests.py --tier comprehensive --require-data    # before a merge, on CPU
uv run tools/run_tests.py --tier comprehensive --require-data --device cuda:0   # and on a GPU
uv run tools/run_tests.py --tier comprehensive --require-data --devices cpu,cuda:0,cuda:1 --balance times.json
uv run tools/run_tests.py --tier quick --domain contact --domain rigid   # some areas only
uv run tools/run_tests.py --tier comprehensive --list            # the tests selected, with tiers; none run
uv run tools/run_tests.py --tier all --times times.json          # each test's seconds, as JSON
CUDA_VISIBLE_DEVICES= uv run tools/run_tests.py                  # CPU with CUDA hidden: nothing reaches the GPU

FEBIO_WARP_TEST_LEVEL=comprehensive FEBIO_WARP_TEST_DEVICE=cuda:0 uv run -m unittest discover -s tests -p 'test_material*.py' -v
```

`tools/run_tests.py` sets `FEBIO_WARP_TEST_DEVICE` and `FEBIO_WARP_TEST_LEVEL`, which [`support.py`](support.py) reads, from `--device` and `--tier` ([environment variables](../docs/compatibility.md#environment-variables)). It prints a header line with each optional input found or missing and ends with the skips by reason; `--require-data` stops a run that would not count.

On a machine with many cores, set `OMP_NUM_THREADS` small (4, say) for CPU runs: a thread per core slows the small host solves of the tests.

## Optional inputs

Some tests need something that is not a dependency, and are skipped without it with the reason in the skip count:

- **The FEBio test suite**: `FEBIO_TEST_SUITE`, a checkout of <https://github.com/febiosoftware/TestSuite>, whose stored values the tests read.
- **The FEBio model repository**: `FEBIO_MODEL_REPOSITORY`, a folder holding `project_153/` and the like as downloaded ([references/model_repository/README.md](../references/model_repository/README.md)).
- **cuDSS**: the `cudss` linear solver needs the `gpu` extra on a machine with a GPU (`uv sync --extra dev --extra gpu`: nvmath-python, CuPy and cuDSS at pinned versions, about 4 GB). So does the `Parametric_Mitral` comparison with FEBio in `test_model_repository.py`, which takes about 2.5 minutes with cuDSS and 18 without. Install the extra before any test run on a GPU.
- **A GPU**: the large shell patches run on a GPU only.
- **FEBio Studio's reader**: the tests that load plot files with it need its `fbs` module, built beside the repository by `tools/build_fbs.sh` and named in `FEBIO_WARP_FBS_MODULE`.

## GPU runs

- The `gpu` extra is the one GPU configuration that is tested. With it a run's default linear solver (`"auto"`) is cuDSS, as for a user, and the tests that need cuDSS run. A GPU without cuDSS is not a tier of its own: what a run does there (the host solve, with a warning) is covered by tests that hide cuDSS (`test_linear_solvers.py`, `Auto`), and the tests that ask for `"direct"` by name solve on the host on any device. Say in the pull request that the `gpu` extra was installed for the GPU run.
- The `gpu-cu12` extra, the check when the GPU pins move, and cards below compute capability 7.5 are in [docs/compatibility.md](../docs/compatibility.md#version-policy).
- GPU time in CI is billed. The `gpu (manual)` workflow runs the quick tier on the project's GPU runner, only when started by hand (Actions, "Run workflow", or `gh workflow run gpu.yml`), never on a push or a pull request. Routine GPU testing is done on a workstation with a GPU.

## GitHub Actions

The CPU job installs the `dev` extra alone and keeps Warp's kernel cache between pull request runs; how, and why runs on `main` start cold, is in the comments of [tests.yml](../.github/workflows/tests.yml).

## Writing a test

- **Areas.** Every test file is in at least one area of `DOMAINS` in [`unittest_suites.py`](unittest_suites.py); put a new file there. A test joins the `ci` tier only by being named in `CI` there, and only a quick-tier test may be. [`test_suites.py`](test_suites.py) fails otherwise. Add to `CI` sparingly: a run with no kernel cache compiles every kernel its tests use, so choose small tests that share kernels with those already listed.
- **Tiers.** Mark a test that takes more than about 5 seconds on CPU or on a GPU with `@comprehensive_tier("what it adds, and about how long")` from `support`, and keep a fast case of the same check in the quick tier. A test over about 30 seconds warm, or a whole application run, takes `@all_tier(...)` instead, again with a faster case left in a lower tier. In a lower run these tests show in the skip count with that reason. For a gradient check, `check_parameter_gradients` takes `parameters` and `entries` to check a few scalars in the quick tier and all of them in a higher one.
- **Device.** A test module that uses Warp starts with `from support import DEVICE, setUpModule, tearDownModule`. While its tests run, `DEVICE` is Warp's current device, and calls that name a device pass `device=DEVICE`; a test that compares CUDA with CPU on purpose names both devices. Pass the device explicitly (`wp.ScopedDevice(device)` or `device=device`): with a GPU present, Warp's default device is `cuda:0`, so a test that relies on it runs on the GPU even in a CPU run. Run kernel tests on CPU and, where available, on CUDA. Decorate a test whose counts on a GPU depend on round-off with `@deterministic_on_gpu` from `support`. `load on device` in the output names the device of each Warp module load.
- **Skips.** A test that cannot run in an environment (no CUDA device, a missing optional dependency) is skipped with a `unittest` skip decorator, so it shows in the skip count, never left out silently.
- **Windows.** The `ci` tier and the modules on paths and run files run on Windows for every pull request; the other tests are meant to. Git may give a tracked text file CRLF line endings: do not compare its bytes or its hash. State `encoding="utf-8"` for text outside ASCII, use `os.devnull`, and close a file before its folder is removed. Write a path into a run file with `.as_posix()`: a backslash is an escape in a TOML string. End a child process with `Popen.kill()`, and raise a signal in the test's own process with `signal.raise_signal`: `os.kill` ends the process there, and no handler runs. What Windows cannot do (a `SIGTERM` from another process, a folder's mode that keeps files out, for most users a symbolic link) is skipped with that reason. A count that round-off decides can differ from Linux on the same processor: allow both (`test_local_axes.py`).
- Never call `wp.clear_kernel_cache()` or `wp.clear_lto_cache()` from a test: it is unsafe when tests run in parallel.
- Tests that do not depend on a device (parsers, file readers) can be plain test methods.

## Tools used with the tests

- `tools/suite_scoreboard.py`: the FEBio test suite inputs against the suite's stored values; its use and stored records are in [references/febio_suite/README.md](../references/febio_suite/README.md).
- `tools/measure_newton.py`: one input with a chosen Newton strategy, material tangent and linear solver, as one line of JSON. State the hardware and library versions with any number taken from it.
- `tools/check_tangent.py`: that the assembled tangent is the derivative of the residual ([sensitivity.md](../docs/design/sensitivity.md), section 12). Run it when adding a term or changing a tangent.
- `tools/compare_with_reference.py`: a run of a model repository input against its stored reference in `references/model_repository/`, with the measures `test_model_repository.py` holds to its tolerances.
