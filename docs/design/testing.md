# Test tiers and runs by area

The tests are split into four nested tiers and sixteen areas, so that GitHub Actions answers one
question quickly (is something broken) and the deeper runs are made on a workstation, chosen by tier
and by area. Section 8 is the rule for how much a change runs, and when. How to run the tests and
how to write one is in [tests/README.md](../../tests/README.md); what is compared with FEBio, and to
what tolerance, is in [verification.md](verification.md).

The form and its rules are in [README.md](README.md#the-form-of-a-note).

## 1. At a glance

```mermaid
flowchart TD
    M["tests/unittest_suites.py<br/>DOMAINS: area to test files<br/>CI: named tests"] --> R
    D["Decorators in the test files<br/>@comprehensive_tier, @all_tier"] --> R
    R["tools/run_tests.py<br/>--tier, --domain, --device, --devices, --require-data, --list, --times"] --> T{Tier}
    T -- ci --> C["Named quick tests only<br/>GitHub Actions, every PR and main"]
    T -- quick --> Q["One case per area<br/>while working"]
    T -- comprehensive --> F["Quick plus the larger cases<br/>workstation, CPU and GPU, once before merge"]
    T -- all --> A["Comprehensive plus the slow workflow tests<br/>workstation, mostly a GPU with cuDSS"]
    G["tests/test_suites.py (guard)<br/>every file has an area,<br/>every CI name loads and is quick,<br/>every area has a CI test"] -. checks .-> M
```

The tiers are nested; what each is for and where it runs is the table of
[tests/README.md](../../tests/README.md#tiers). `ci` is opt in: a test is in it only if the manifest
names it, so new tests do not grow it, and every `ci` test is a quick test, so a quick run covers
what Actions covers.

## 2. Design

**Following Warp.** Warp keeps its suites in one file, `warp/tests/unittest_suites.py`, as named
lists, and its runner takes a suite by name. The manifest here has the same name and shape, and the
runner selects from it. Warp's parallel runner is not taken over.

**`tests/support.py`.** `FEBIO_WARP_TEST_LEVEL` takes `quick` (the default), `comprehensive` or
`all`; the value `full` stops with a message naming the others. `comprehensive_tier(reason)` and
`all_tier(reason)` are `unittest` skips, so a test above the run's tier is counted as skipped with
its reason. Both record the tier, which `tier_of` reads for the runner and the guard.
The thresholds (about 5 s for `comprehensive`; about 30 s warm, or a whole application run, for
`all`) are in [tests/README.md](../../tests/README.md#writing-a-test).

**`tests/unittest_suites.py`.** `DOMAINS` maps sixteen areas, named after the packages of
`src/febio_warp/` where one fits, to their test files, written out so that a new file is placed on
purpose; a file may be in several. `CI` names the `ci` tests as `unittest` takes them: a module, a
class or one test.

**`tools/run_tests.py`.** Standard library only; its module docstring is the reference. It sets the
level and the device before any test module is imported (`ci` runs at level `quick`), and runs in one
process, serially. Its header line names the tier, areas, device, tests selected, the commit and
whether the tree is clean, and each optional input of `INPUTS` found or missing; the run ends with
the skips by reason (`SKIP_REASONS`). `--require-data` stops before any test runs, with status 2,
when an input of `REQUIRED` is missing: the FEBio test suite, the model repository, or cuDSS on a
CUDA device. `--devices` runs one tier on several devices at once, one process each, split by module
(the CPU every module, the CUDA devices a share each, balanced by the seconds of `--balance` files; without one, by the number of tests).
`tests/test_run_tests.py` holds the header, the skips, `--require-data` and the split.

**`tests/test_suites.py`.** Fails when a test file is in no area, the manifest names a file that
does not exist, a `CI` name does not load or names a test above quick, or an area has no `ci` test.

**GitHub Actions.** `.github/workflows/tests.yml` runs `lint` (the lockfile and pre-commit) and
`cpu` on every pull request and push to `main`. `cpu` installs the `dev` extra, checks out FEBio's
test suite at `986005f`, and runs `tools/run_tests.py --tier ci`, keeping Warp's kernel cache between
pull request runs as its comments describe. `cpu-windows` runs the same tier on Windows, and the
modules that meet paths, symlinks and run files; `tools/merge_pr.sh` warns when it is not green. `.github/workflows/gpu.yml` runs the quick tier on a
billed GPU runner, only when started by hand.

**The scoreboard.** `tools/suite_scoreboard.py --compare` checks FEBio's test suite against the
record of its device class, `references/febio_suite/scoreboard_cpu.json` or `scoreboard_gpu.json`
([verification.md](verification.md)).

## 3. Measurements

Tiers are assigned from warm times: compiling kernels dominates a cold run
(`test_stress_and_tangent_match_febio` takes 0.6 s warm and 113 s cold on the CPU of the table).

### Standing measurements

The times of `66447ca` are of a suite of 1,372 tests; a timed round on merged `main` replaces them.

| Measurement | Value | Device class | Versions | Commit | Date |
| --- | --- | --- | --- | --- | --- |
| Tests per tier, lowest tier (`--list`) | `ci` 141; quick 2,139; comprehensive 131; all 20; 2,290 in all | | | `b504a18` | 2026-12-20 |
| Summed test times, cumulative quick, comprehensive, all, `ci`: warm | CPU 12.2, 21.2, 35.4 min, 25 s; P100 16.5, 28.9, 39.9 min, 33 s | Two Xeon sockets, `OMP_NUM_THREADS=4`; Tesla P100 | Warp 1.20.0, cuDSS 0.8.0.10 | `66447ca` | 2026-12-03 |
| The same, cold | CPU 31.4, 43.2, 61.3 min, 122 s; P100 49.3, 77.6, 98.0 min | as above | as above | `66447ca` | 2026-12-03 |
| The `ci` list of then (56 tests) alone, empty cache | 232 s, 95 kernel modules | Two Xeon sockets | Warp 1.20.0 | `66447ca` | 2026-12-03 |
| A whole round side by side: CPU; GPUs split over two cards; scoreboard compare | about 25 min: 24, 19, 3 to 5 min | Two Quadro RTX 8000, cuDSS | not recorded | not recorded | 2026-12 |

A whole round on a workstation with two RTX 6000 Ada was about 30 % shorter once FEBio Studio's reader
ran on one thread ([finding](../../findings/2026-12-19_plot-file-tests-thread-spin.md)).

## 4. What is in `all`

A test over about 30 s warm, or a whole application run, goes to `all` when a faster case of the
same check stays below; `--list` names them. Seven stay below `all` because no faster case exists
(TT2), the exceptions of section 8.4:

- the `Parametric_Mitral` comparison with FEBio (`test_model_repository.py`, cuDSS only; 154 s on a GPU);
- the open mitral input to first contact (`test_valve_closure.py`, cuDSS; 32 s);
- the three dynamic shell patches against FEBio (`test_dynamics.py`, GPU only; 119 s);
- the shell patch on spring chords (`test_truss_and_spring_elements.py`, GPU only; 60 s);
- the quick reverse sweep of the fiber beam against differences of runs
  (`test_invariant_beam_fibers.py`; 24 s CPU, 41 s GPU);
- the small frame deployment to t = 1.3 against FEBio (`tests/test_tpvr_small_deploy.py`,
  `ShortTests`; 70 s CPU, 2.3 s GPU), the only check past the crimp;
- the gradient of a small valve through its closing (`test_valve_gradient.py`, `SmallValve`; 11 to 13 s
  CPU, about 75 s on a busy GPU), the fast case of the mitral closure in `all`.

The times are warm, from the old note; no commit was recorded. A review on two RTX 6000 Ada found no
other comprehensive test over about 30 s warm.

## 5. What Actions does not check

Actions runs the `ci` tier: the repository checks and one to three small tests per area, mostly
agreement with FEBio on the smallest stored case. It does not run the rest of the quick tier, nor
anything above it: most FEBio suite comparisons, agreement beyond the case named for each area, the
larger problems, and most gradient checks. Those run when the author runs the comprehensive tier,
and the pull request says where. Nothing runs them on a schedule (TT3).

## 6. Decision points

| Id | Question | Decision |
| --- | --- | --- |
| TT1 | Is the `ci` list the right one? | About two per area: 56 tests ran in 232 s from an empty cache at `66447ca` (section 3); the tier has since grown to 141. Over budget: one material for the material-point test, one Krylov method, no tet4 test |
| TT2 | Move the tests with no faster case of the same check to `all`? | No; they are listed in section 4 |
| TT3 | A scheduled run of quick or comprehensive, on a hosted or a workstation runner | None. A merge that skips the comprehensive run at its final commit is caught by nothing |
| TT4 | Remove redundant tests | By section 7's method, when the budget of 8.4 is passed; merging tests that share a run is the next lever |
| TT5 | The comment and level of `gpu.yml` | Settled: it runs the quick tier and says so |
| TT6 | The thresholds and budget of a guard on stored times (section 8.4) | Not built. Proposed: twice the tier thresholds, and the comprehensive time of a review plus 20 %; in `tests/data/times/`, one `--times` file per device class from a whole round that counts (8.2) on merged `main`, without the host |
| TT7 | Skip, in a GPU round, the tests that never touch the device, which the CPU round ran | Open: worth a decorator only if their share of a GPU round is over about 2 minutes |
| TT8 | The runner states what a run had, and `--require-data` stops a run that would not count | Built (section 2; `tests/test_run_tests.py`) |
| TT9 | Move the plot-file tests of FEBio Studio's reader (`test_febio_studio_plot_files.py`) to `all`? | No: their cost was the reader's threads spinning, now one thread (`tests/studio_support.py`; [finding](../../findings/2026-12-19_plot-file-tests-thread-spin.md)), and no faster check of the reader exists |
| TT10 | One command for a whole round, the GPU half split between cards with no test run twice | Built: `--devices` (section 2). The scoreboard compare is not split |
| TT11 | One tool for a two-arm sweep of the small inputs, not a script per change | Built: `tools/ab_sweep.py` (`tests/test_ab_sweep.py`); below |

**TT11, `tools/ab_sweep.py`.** `run` records one arm over every runnable input of
`references/small_problems/inputs`: counts, guard counters, times and end state. `compare A B` exits
1 on a lost input, a count that differs or an end state over 1e-6; `--repeats N` judges each
difference against the arm's own spread, and time follows `tools/time_applications.py`. A difference
on a contact input whose time steps vary from run to run is rerun before it is reported.

## 7. Redundant tests

A test is redundant when another test makes the same check: the same quantity, by the same route, to
the same or a looser tolerance, with nothing else exercised. A new test is added only after this
check, and the review of whole areas by it is repeated as section 8.4 says. One overlap is kept
open: the six contact problems of the suite that `test_tied.py` and `test_sliding_pair.py` compare
(co26, co07, co41, sh28, co34, co47) are left out of `FEBIO_STRATEGY` of `test_febio_suite.py` and
count as compared; those files hold the norm to 1e-9, where the strategy loop holds 1e-10, and
whether to tighten them is open.

## 8. How much to run, and when

**Why.** A review of one series of pull requests to the linear solvers found the tiers right and the
suite not too long, and the use of them wrong:

- The comprehensive tier had become the working loop: run per commit, and again after each fix. The
  rule says "before a merge".
- "The whole tier" did not mean one thing. The FEBio test suite and the model repository were
  present in some runs and missing in others, and the runner did not say which.
- The scoreboard compare was made on the CPU for changes that only a GPU run could show.
- Repeats and sweeps were made per change where once per series would have shown the same.

One whole round, side by side on a workstation with two GPUs, takes about 25 minutes (section 3).
The 65 to 77 minutes seen before were one device at a time on shared cards; the cost was the number
of rounds, not the length of one.

### 8.1 The rule

| When | Ordinary change | Shared code |
| --- | --- | --- |
| While working | `--tier quick --domain <area>`, and the test files being changed, by name | The same |
| After a review fix | The named files and the touched area | The same; the whole tier again only if the fix reaches shared code outside that area |
| Once, at the final commit | `--tier comprehensive --domain <areas>` on CPU, and on a GPU for code that runs on the device; `--tier ci`; pre-commit (5 to 10 minutes) | The whole comprehensive tier on CPU and on a GPU, and the scoreboard compare on the device the change reaches, side by side (25 to 30 minutes) |
| Before the merge | The branch contains the present `main`, with `lint` and `cpu` green at that commit (`tools/merge_pr.sh`). If source came in: the branch's areas again, comprehensive tier | The same |
| A test that failed once and passed on a rerun | Repeat that test only | The same |
| Sweeps, probes and timings made as evidence | Not needed | Once per series of pull requests, and again for the change that alters what is measured; a sweep of the small inputs with `tools/ab_sweep.py` (TT11) |
| The CUDA 12 check (`gpu-cu12`) | Not needed | Only when the pinned GPU packages change, on any GPU. Cards below compute capability 7.5 are not checked per change ([compatibility](../compatibility.md#version-policy)) |

A sweep of the small inputs, before and after a change, is `tools/ab_sweep.py`, not a script written
for the change: `run` once per arm (`--set` or `--checkout`) on both cards with `--devices`, then
`compare A B --repeats 2`, which reruns only the inputs that differ (TT11).

A change to documents, comments or tests only runs pre-commit and the `ci` tier, and a changed test
file by name on the devices it runs on.

**Shared code** is `src/febio_warp/assembly/`, `analysis/`, `solvers/`, `io/` and `output/`,
`tests/support.py`, `tools/run_tests.py`, and a change of a pinned dependency (Warp, cuDSS,
nvmath-python, CuPy). When unsure whether a change is shared, it is. **Code that runs on the
device** is a kernel, or the code that launches one or moves arrays to and from it; a tool, a reader
or a document is not.

The final run is made once. A review fix after it follows the second row; it does not start the
final run again unless it reaches shared code.

A change to the sequence of the cuDSS solvers, or a move of the Warp, cuDSS, nvmath-python or CuPy
pin, also takes rule 5 of [linear_solve.md](linear_solve.md), "Rules for every cuDSS solver": the
read-back test, and the applications timed alone against the previous commit with analysis seconds
and counts.

### 8.2 A run that counts

A comprehensive run counts toward a merge when the FEBio test suite (`FEBIO_TEST_SUITE`) and the
model repository (`FEBIO_MODEL_REPOSITORY`) were found and, on a GPU, cuDSS was installed (the `gpu`
extra). Without them the tests that need them are skipped, and the run is a smaller one under the
same name. The runner names what it found in the header line (TT8), and `--require-data` stops a run
that would not count before any test runs; use it for every run that is to count. A whole round is
one command, `--devices cpu,cuda:0,cuda:1` with `--balance` and an earlier `--times` file (without one, by the number of tests; section 2, TT10). FEBio Studio's `fbs` reader is reported in
the header and not required: only `tests/test_febio_studio_plot_files.py` reads it, and its three
classes skip without it. The line `skipped:` at the end gives the skips by reason, so a reviewer can
see what the run left out.

### 8.3 What the pull request states

The header line of each run that counts, one per run, and for shared code what the scoreboard
compare printed. The line names the tier, the areas, the device and the number of tests, the commit
and whether the tree was clean, and each optional input found or missing (TT8). A reviewer checks
two things against the rule: that the areas cover what the change reaches, and that nothing wider or
more frequent was run than the table asks.

### 8.4 Keeping it so

- **A check before a comprehensive run** (`AGENTS.md`, "How much to run"): is this the final commit;
  does the change reach every area and device selected; is the optional data there. If one answer is
  no, a smaller run is the right one.
- **A new test** says in its decorator what it adds and its measured warm time, and is added only
  after a look for a test that already makes the same check (section 7 has the method: the same
  quantity, the same route, the same or a looser tolerance, nothing else exercised).
- **Planned, a guard on stored times** (TT6): a `--times` file kept in the repository (`tests/data/times/`), and `tests/test_suites.py`
  fails when a test whose stored time is over twice a tier's
  threshold sits below that tier and is not in the written list of exceptions (the seven of TT2), when
  the summed comprehensive time passes a budget in `tests/unittest_suites.py`, or when more than a
  tenth of the tests are missing from the file. It reads stored numbers and times nothing itself, so
  it can run in `ci`.
- **The review of section 7 is repeated when the budget is passed**, for the areas that grew: tests
  are removed or moved, or the budget is raised here with the date and the reason. No review is made
  on a calendar.
