# Test tiers and runs by area

First version, December 3, 2026. The tiers and the runner are built; the choice of the `ci` list and of the tests in `all` is open to review (section 6). How much to run, and when, is section 8 (December 19, 2026).

Decided December 4, 2026: before a merge, the comprehensive tier runs for the areas the change reaches (`--domain`), on CPU and, for code that runs on the device, on a GPU, and the whole tier for shared code or when unsure; the pull request states what ran.

Decided December 17, 2026 (Handoff BG5): a change to shared code (`assembly`, `analysis`, `solvers`, `io`, `output`) also runs the suite scoreboard on the CPU against the stored one before a merge (`tools/suite_scoreboard.py --compare references/febio_suite/scoreboard_cpu.json`), and the pull request says what it printed.

Decided December 19, 2026: the comprehensive tier runs once per pull request, at its final commit, not per commit and not again after each review fix; while working and after a fix, the quick tier of the touched area and the named test files run (section 8). A run counts as the comprehensive tier only with the optional data present (section 8.2). The scoreboard compare of December 17 is made on the device the change reaches (the CPU for code that runs on the host only, a GPU for code that runs on the device), not always on the CPU.

**Why.** GitHub Actions ran the full tier on every pull request: 1,372 tests, 20 to 37 minutes cold on a hosted runner, most of it compiling Warp kernels. Actions should answer one question quickly, whether something is broken, and the deeper runs belong on the lab's machines, chosen by tier and by area.

## 1. At a glance

```mermaid
flowchart TD
    M["tests/unittest_suites.py<br/>DOMAINS: area to test files<br/>CI: named tests"] --> R
    D["Decorators in the test files<br/>@comprehensive_tier, @all_tier"] --> R
    R["tools/run_tests.py<br/>--tier, --domain, --device, --list, --times"] --> T{Tier}
    T -- ci --> C["Named tests only<br/>GitHub Actions, every PR and main"]
    T -- quick --> Q["One case per area<br/>while working"]
    T -- comprehensive --> F["Quick plus the larger cases<br/>lab machine, CPU and GPU, before merge"]
    T -- all --> A["Comprehensive plus the slow workflow tests<br/>lab machine, for a specific workflow"]
    G["tests/test_suites.py (guard)<br/>every file has an area,<br/>every CI name loads and is quick,<br/>every area has a CI test"] -. checks .-> M
```

| Tier | What it is for | Where it runs | Tests (lowest tier) |
| --- | --- | --- | --- |
| `ci` | Is something broken | GitHub Actions, CPU | 56 named quick tests |
| `quick` | Working on a change | Lab machine, CPU or GPU | 1,303 |
| `comprehensive` | Before a merge | Lab machine, CPU and GPU | 67 |
| `all` | A specific workflow | Lab machine, mostly a GPU with cuDSS | 9 |

The counts are at the merge of `main` at `2e2fb06` (1,379 tests); the measurements of section 3 were made at `66447ca`, before FEBio develop's contact potential became the default, and were not repeated. The tiers are nested. `ci` is opt in: a test is in it only if the manifest names it, so new tests do not grow it, and every `ci` test is a quick test, so a quick run covers what Actions covers.

## 2. Design

**Following Warp.** Warp keeps its suites in one file, `warp/tests/unittest_suites.py`, as named lists, and its runner takes a suite by name. The manifest here has the same name and shape; the runner selects from it. Warp's parallel runner is not taken over (a question with the Warp team, Handoff P).

**`tests/support.py`.** `FEBIO_WARP_TEST_LEVEL` takes `quick` (the default), `comprehensive` or `all`; `full`, the old name, stops with a message naming the new values. `comprehensive_tier(reason)` and `all_tier(reason)` are `unittest` skips, so a test above the run's tier is counted as skipped with its reason. Both also record the tier on the test (`tier_of`), which the runner and the guard read.

**`tests/unittest_suites.py`.** `DOMAINS` maps sixteen areas, named after the packages of `src/febio_warp/` where one fits, to their test files, written out so that a new file is placed on purpose; a file may be in several. `CI` names the `ci` tests as `unittest` takes them (module, class or test).

**`tools/run_tests.py`.** Standard library only. Sets the two environment variables before any test module is imported, loads by module (for an area) or by name (for `ci`), runs in one process, serially, and prints one header line (tier, areas, device, tests selected, the commit and whether the tree is clean, and each optional input found or missing) and, at the end, the skips counted by reason. `--list` prints each test with its lowest tier and the count per tier; `--times FILE` writes each test's seconds, outcome and the kernel modules added to Warp's cache while it ran, with the commit, the inputs and the skips. `--require-data` stops before any test runs when an input a run needs to count is missing (section 8.2). `--devices` runs the tier on several devices at once, one process each, split by module and balanced by `--balance` (TT10). Exits non-zero on a failure, an error, no test selected, or (2) a missing input under `--require-data`. `unittest discover` keeps working for quick, comprehensive and all.

**`tests/test_suites.py`.** Fails when a test file is in no area, the manifest names a file that does not exist, a `CI` name does not load or names a test above quick, or an area has no `ci` test. Each of the five was broken on purpose and seen to fail.

## 3. Measurements

Machine: a workstation with two Xeon sockets (32 threads) and a Tesla P100 16 GB (driver 580.178.04); Warp 1.20.0+cu12, Python 3.12.16; cuDSS 0.8.0.10 through nvmath-python 1.0.1 and CuPy 14.2.0 for the GPU runs; the FEBio test suite at `986005f` and the model repository present; FEBio Studio's reader not built (those tests skipped). Base commit `66447ca`, where every test was in quick or full. `OMP_NUM_THREADS=4`.

| Run | Tests | Skipped | Failed | Wall |
| --- | --- | --- | --- | --- |
| CPU, empty kernel cache, one process | 1,372 | 28 | 0 | 62 min (386 kernel modules compiled) |
| P100, empty kernel cache, one process | 1,372 | 13 | 0 | 99 min (370 modules) |
| CPU, warm cache, files split over 7 processes | 1,372 | 28 | 0 | 13 min |
| P100, warm cache, files split over 6 GPUs | 1,372 | 13 | 0 | 14 min |

The cold CPU and GPU runs were made side by side; the warm runs ran each file in its own process, several at once, so the CPU warm times carry some contention. Time in `setUpClass` is not in any test's time.

Sum of test times by tier, cumulative, with the tiers as assigned in this change:

| | quick | comprehensive | all | `ci` list |
| --- | --- | --- | --- | --- |
| CPU warm | 12.2 min | 21.2 min | 35.4 min | 25 s |
| P100 warm | 16.5 min | 28.9 min | 39.9 min | 33 s |
| CPU cold | 31.4 min | 43.2 min | 61.3 min | 122 s |
| P100 cold | 49.3 min | 77.6 min | 98.0 min | |

The `ci` list on its own, one process, empty kernel cache, CUDA hidden as on a hosted runner: 56 tests passed in 232 s wall, compiling 95 kernel modules. One test, the material-point agreement over every material law, took 110 s of it (21 modules). The same tests cost 122 s within the whole cold run above because other tests had compiled their kernels first. Hosted runners were faster than this machine cold (the full tier took 20 to 37 minutes there and 62 minutes here); the Actions time of the `ci` tier is measured on the pull request.

What compilation does to a test's time: `test_stress_and_tangent_match_febio` takes 0.6 s warm on CPU and 113 s cold; the cold times are not the ones to assign tiers from.

Tests per area and lowest tier (a file in several areas is counted in each):

| Area | ci | quick | comprehensive | all |
| --- | --- | --- | --- | --- |
| `model` | 8 | 129 | 2 | 0 |
| `materials` | 3 | 163 | 9 | 0 |
| `elements` | 2 | 87 | 4 | 0 |
| `beams` | 1 | 130 | 1 | 2 |
| `trusses` | 2 | 156 | 9 | 4 |
| `contact` | 2 | 227 | 7 | 3 |
| `constraints` | 1 | 110 | 9 | 1 |
| `rigid` | 2 | 81 | 1 | 1 |
| `loads` | 2 | 62 | 3 | 0 |
| `solvers` | 2 | 92 | 9 | 0 |
| `analysis` | 3 | 132 | 9 | 0 |
| `sensitivity` | 2 | 89 | 8 | 4 |
| `output` | 6 | 73 | 3 | 0 |
| `valve` | 2 | 44 | 7 | 0 |
| `febio-suite` | 11 | 14 | 4 | 1 |
| `tooling` | 22 | 30 | 0 | 0 |

## 4. What moved to `all`

Eleven tests over about 30 s warm on CPU or on the GPU, each with a faster case of the same check left in quick or comprehensive; the times are in their decorators. The closure gradient through 60 steps with self-contact (217 s CPU, 145 s GPU); FEBio's strategy on the other 41 BFGS and Broyden problems of the suite (207, 173); the three every-scalar gradient tables of the truss laws (22 to 101); the gradient through the superelastic ring's history (92, 50); suite problems co07 and sh28 of the sliding-elastic interface (63 and 51 on CPU, 15 and 1 on the GPU); the moving wall and the falling ball (59, 3); bt04's 3600 steps (26, 50); every contact measure through the self-contact solve (44, 30).

Not moved, because no faster case of the same check exists (decision TT2): the `Parametric_Mitral` comparison with FEBio (154 s on the GPU, cuDSS only), the open mitral input to first contact (32 s, cuDSS), the three dynamic shell patches against FEBio (119 s, GPU only), the shell patch on spring chords (60 s, GPU only), and the quick reverse sweep of the fiber beam against differences of runs (24 s CPU, 41 s GPU), the TPVR small deployment to t = 1.3 against FEBio (`test_tpvr_small_deploy.ShortTests`, 70 s CPU, 2.3 s GPU; added December 19, 2026: the deployment past the crimp has no other check below `all`).

**Review of December 19, 2026 (a workstation with two RTX 6000 Ada, a whole round with the test suite, the model repository and FEBio Studio's reader; times alone on CPU / GPU).** Nothing else moved. No comprehensive test other than those above is over about 30 s warm: the coarse grid of the closed-form shells (30 s CPU, 16 s GPU), the gradient of the crimped radius (21, 30) and the mini clip grasped by sticky contact (22, 25) stay. `RetryPathEveryKind` no longer makes the one run of `RetryPath` it repeated (a non-finite residual late; 55 to 50 s CPU, 86 to 81 s GPU). The plot-file tests, which took a third of the round, stay where they are: their cost was contention, not the tests (decision TT9). A whole round on that workstation (comprehensive, `--require-data`, CPU and the two GPU halves side by side) went from 2,050 s to 1,445 s on the CPU and from 1,915 s to 1,355 s on the longer GPU half; the plot-file module from 639 s to 17 s on the CPU and 624 s to 18 s on the GPU, and the other tests ran faster too, with no thread spinning beside them. These round times are that workstation's and do not compare with the times of section 8, which are another machine's; the ratio (30 % shorter) is what carries over.

## 5. What Actions no longer checks

Until this change Actions ran every quick and full test on CPU. It now runs 56: the repository checks (imports, links, the register of what goes past FEBio, the manifest) and one to three small tests per area, mostly agreement with FEBio on the smallest stored case. It no longer runs, on any pull request, the other 1,242 quick tests and the 78 above quick: among them the FEBio suite comparisons beyond six problems, the agreement with FEBio of every element, material and interface beyond the small case named for its area, the larger agreement problems, and the gradient checks beyond one or two per area. Those run when the author runs the comprehensive tier, and the pull request says where. Nothing runs them on a schedule (decision TT3).

## 6. Decision points

| # | Question | As built |
| --- | --- | --- |
| TT1 | Is the `ci` list the right one? | 56 tests, about two per area, 232 s cold on the workstation of section 3. If Actions is over budget: one material for the material-point test (about -100 s), one Krylov method for the linear solvers (about -20 s), drop the tet4 test (about -18 s) |
| TT2 | Move the six tests with no faster case of the same check to `all`? | Left where they are; listed in section 4 |
| TT3 | A scheduled run of quick or comprehensive, on a hosted or a lab runner | None. A merge that skips the local comprehensive run is caught by nothing |
| TT4 | Remove redundant tests | Section 7: nine removed after a review of the whole suite; the merges of tests that share a run are the next lever for quick-tier time; the first candidates |
| TT5 | `gpu.yml` still says "full tier" in a comment and runs `unittest discover` at quick | Not touched (it is the billed runner) |
| TT6 | The thresholds and the budget of a guard on stored times (section 8.4) | Not built. Proposed: twice the tier thresholds, and the comprehensive time measured when the slow tests are reviewed, plus 20%. Proposed place for the stored times: `tests/data/times/`, one `--times` file per device class of a whole round (`comprehensive_cpu.json`, `comprehensive_<card>.json`), with the header fields of TT8 that say what the run had; a file is replaced only by a whole round that counts (8.2). A stored file keeps the header and each test's seconds, without the host, and one file per device class (the two GPU halves merged); it is stored together with the guard, from one round on merged `main` |
| TT7 | Skip, in a GPU round, the tests that never touch the device (tooling, input reading, the manifest), which the CPU round already ran | Not decided. Measure their share of a GPU round first; worth a decorator in `tests/support.py` only above about 2 minutes |
| TT8 | The runner states what a run had: the commit and whether the tree is clean, the FEBio test suite, the model repository and cuDSS found or not, skips grouped by reason, and `--require-data` to stop when one is missing (section 8.2) | Built (`e65aa02`). The header line names the commit, whether the tree is clean, and each optional input found or missing: the test suite, the model repository, FEBio Studio's `fbs` reader, and cuDSS on a CUDA device. The `--times` file records the same. The run ends with its skips counted by reason (`SKIP_REASONS` in `tools/run_tests.py`; a message no pattern matches is "other"). `--require-data` stops before any test runs when the suite, the model repository or, on a CUDA device, cuDSS is missing; the `fbs` reader is reported, not required. Tested in `tests/test_run_tests.py` |
| TT9 | Move the tests that load plot files in FEBio Studio's reader (`test_febio_studio_plot_files.py`) to `all`, or keep them below it? | Kept where they are (December 19, 2026). In a whole round they took about 640 s on the CPU and 625 s on a GPU, a third of each round, against 18 s for the module alone: the OpenMP threads of the libraries built into `fbs` spin while they wait, and with every core busy one load took 10.0 s instead of 0.9 s. The reader now runs on one thread (`tests/studio_support.py`). Moving them was proposed only if a faster check of FEBio Studio reading stayed below `all`; none exists (the other plot-file tests check the writer against this repository's reader), so that proposal is withdrawn |
| TT10 | One command for a whole round: the CPU and the GPUs at once, the GPU half split between the cards with no test run twice (section 8.2) | Built (`c976dd9`). `tools/run_tests.py --devices cpu,cuda:0,cuda:1` starts one process per device. It splits by test module, so that a module's `setUpModule` and kernels stay in one process. The CPU runs every module, and the CUDA devices share them out, longest first to the least loaded, by the seconds of `--balance` files (a module they do not time weighs its tests at their mean), or by the number of tests, which the line `devices ...` says. Each device prints its header line, and a last line gives each device's tests, result and wall time, and the skips of all. `--times` writes one file, each test with its device. The exit status is not zero if any device's is not. The suite scoreboard compare is not split: it is one device's compare against the stored record of its device class (section 8.1) |
| TT11 | One tool for a sweep of the small inputs in two arms, in place of a sweep written by hand for each change (four on December 19, 2026: the matching on and off, two retry rules, and the inputs whose failed steps were retried) | Built (`f1a4b74`, `5ddeec9`, `0bdcd78`, `880756f`, `2315840`). `tools/ab_sweep.py run` writes one record per arm: every input of `references/small_problems/inputs` that `inspect_model` finds runnable, each in a process of its own, with `--preset febio_warp` or the defaults where the preset refuses the input (recorded, with why). An arm is run choices, arguments of `run` (`linear_solver`, `factor_dtype`, `refine`) and module settings (`--set`), or another checkout and its environment (`--checkout`); a named linear setting is a list of such `--set` pairs. Per input: the steps, iterations, failed time steps, analyses and factorizations, the wall time and the analysis seconds, the guard's counters (with FP32 factors, the refinement's slow solves and largest contraction), how a run stopped, and the end state (norm, largest |u|, hash, and the displacement for `compare`); per record the commit, the versions and the processes on the GPUs. `--devices` shares the inputs between cards as `run_tests.py --devices` does, and marks the timing shared. `compare A B` gives the lost and gained inputs, the counts that differ, the end-state differences largest first (flagged over 1e-9 and 1e-6) and the guard's counters, and exits 1 on a lost input, a count that differs, or an end state over 1e-6; with `--repeats N` it reruns the inputs that differ and judges each difference against the spread of the arm's own runs. It reads time by the pin gate's rules (`tools/time_applications.py`): the host's load before and after each input, a loaded host's times not counted, and slower meaning beyond the spread capped at 5 %. Three runs can miss an input's spread: in the sweep that checked the tool (two commits with the same source), two contact inputs whose time steps vary from run to run were found beyond it, and more runs put both arms on the same values; such a finding is rerun before it is reported |

## 7. Redundant tests removed

A review of every test file for checks that another test already makes (the same quantity, the same route, the same or a looser tolerance, nothing else exercised) removed nine tests:

- Seven duplicates: `test_run_path_fem`'s tet4 block against FEBio (also in `test_tet4_dedicated`, in `ci`); `test_tri3_pressure`'s `bk_tet4_pressure` (also in `test_tet4_dedicated`); a refusal of the augmented three-field solid in `test_run_path` (also in `test_three_field`); two coverage checks in `test_tet4_mass` and `test_tied` that other tests make first; `test_contact_potential`'s tape gradient of the pair kernel (covered by two tests of the same set-up); and `test_history_adjoint.DynamicRunsInFull` (the same problem and check as `DynamicRuns`).
- Two of the three every-scalar gradient tables of the truss laws (static and dynamic). The other entries of each array take the same kernels at another index; the quick rows now also difference the slack truss, the other branch of the tension-only and smooth laws, and check its exact zeros in a static step. The chord-tension table stays in `all`: it is the only check of the direct part for four laws.

And from `FEBIO_STRATEGY` of `test_febio_suite`, six contact problems (co26, co07, co41, sh28, co34, co47) that `test_tied` and `test_sliding_pair` compare with the same build and the same stored steps, iterations and norm. They still count as compared. The loop held their norm to 1e-10 and the per-file tests hold 1e-9; whether to tighten those is open. The loop now takes 45 s on CPU and 44 s on a P100, warm (207 and 173 before).

In the same change, `test_sensitivity_over_steps` was found to run its "static" quasi-Newton case as a dynamic one (the input is dynamic and the helper only ever set DYNAMIC). It now runs static, and passes on CPU and on a P100: the first test of a static quasi-Newton solve with its adjoint.

The changed files at the all level, on the workstation of section 3, warm: 157 tests, passed on CPU (387 s) and on a P100 with cuDSS (339 s, one skip).

## 8. How much to run, and when

**Why.** A review of one series of pull requests to the linear solvers (December 2026) found the tiers right and the suite not too long, and the use of them wrong:

- The comprehensive tier had become the working loop: run per commit, and again after each fix. The decision of December 4 says "before a merge".
- "The whole tier" did not mean one thing. The FEBio test suite and the model repository were present in some runs and missing in others, and the runner did not say which.
- The scoreboard compare was made on the CPU for changes that only a GPU run could show.
- Repeats and sweeps were made per change where once per series would have shown the same.

One whole round, run side by side on a workstation with two GPUs (Quadro RTX 8000, cuDSS), takes about 25 minutes: the comprehensive tier on CPU 24 minutes, on the GPUs split over the two cards 19 minutes, the scoreboard compare 3 to 5 minutes. The 65 to 77 minutes seen earlier were one device at a time, on cards shared with other runs. The cost was the number of rounds, not the length of one.

### 8.1 The rule

| When | Ordinary change | Shared code |
| --- | --- | --- |
| While working | `--tier quick --domain <area>`, and the test files being changed, by name | The same |
| After a review fix | The named files and the touched area | The same; the whole tier again only if the fix reaches shared code outside that area |
| Once, at the final commit | `--tier comprehensive --domain <areas>` on CPU, and on a GPU for code that runs on the device; `--tier ci`; pre-commit (5 to 10 minutes) | The whole comprehensive tier on CPU and on a GPU, and the scoreboard compare on the device the change reaches, side by side (25 to 30 minutes) |
| A test that failed once and passed on a rerun | Repeat that test only | The same |
| Sweeps, probes and timings made as evidence | Not needed | Once per series of pull requests, and again for the change that alters what is measured; a sweep of the small inputs with `tools/ab_sweep.py` (TT11) |
| The CUDA 12 check (CONTRIBUTING, `gpu-cu12`) | Not needed | Only when the pinned GPU packages change, on any GPU. Cards below compute capability 7.5 are not checked per change (decided December 19, 2026; [compatibility](../compatibility.md#version-policy)) |

A sweep of the small inputs, before and after a change, is `tools/ab_sweep.py`, not a script written for the change: `run` once per arm (a setting with `--set`, another commit with `--checkout`), on both cards with `--devices`, and `compare A B --repeats 2`, which reruns only the inputs that differ and says which differences lie within an arm's own spread (TT11).

A change to documents, comments or tests only runs pre-commit and the `ci` tier, and a changed test file by name on the devices it runs on.

**Shared code** is `src/febio_warp/assembly/`, `analysis/`, `solvers/`, `io/` and `output/`, `tests/support.py`, `tools/run_tests.py`, and a change of a pinned dependency (Warp, cuDSS, nvmath-python, CuPy). When unsure whether a change is shared, it is. **Code that runs on the device** is a kernel, or the code that launches one or moves arrays to and from it; a tool, a reader or a document is not.

The final run is made once. A review fix after it follows the second row; it does not start the final run again unless it reaches shared code.

A change to the sequence of the cuDSS solvers, or a move of the Warp, cuDSS, nvmath-python or CuPy pin, also takes rule 5 of [linear_solve.md](linear_solve.md), "Rules for every cuDSS solver": the read-back test, and the applications timed alone against the previous commit with analysis seconds and counts.

### 8.2 A run that counts

A comprehensive run counts toward a merge when the FEBio test suite (`FEBIO_TEST_SUITE`) and the model repository (`FEBIO_MODEL_REPOSITORY`) were found and, on a GPU, cuDSS was installed (the `gpu` extra). Without them the tests that need them are skipped, and the run is a smaller one under the same name. The runner names what it found in the header line (TT8), and `--require-data` stops a run that would not count before any test runs; use it for every run that is to count. A whole round is one command: `--devices cpu,cuda:0,cuda:1` runs the tier on the CPU and on both GPUs at once, each device in a process of its own, the CPU every module and the GPUs a share each, split by module and balanced by the seconds of an earlier `--times` file (`--balance`; without one, by the number of tests), and ends with one line for all of them (TT10). FEBio Studio's `fbs` reader is reported in the header and not required: only `tests/test_febio_studio_plot_files.py` reads it, and its three classes skip without it. The line `skipped:` at the end gives the skips by reason, so a reviewer can see what the run left out.

### 8.3 What the pull request states

The header line of each run that counts, one per run, and for shared code what the scoreboard compare printed. The line names the tier, the areas, the device and the number of tests, the commit and whether the tree was clean, and each optional input found or missing (TT8). A reviewer checks two things against the rule: that the areas cover what the change reaches, and that nothing wider or more frequent was run than the table asks.

### 8.4 Keeping it so

- **A check before a comprehensive run** (`AGENTS.md`, "How much to run"): is this the final commit; does the change reach every area and device selected; is the optional data there. If one answer is no, a smaller run is the right one.
- **A new test** says in its decorator what it adds and its measured warm time, and is added only after a look for a test that already makes the same check (section 7 has the method: the same quantity, the same route, the same or a looser tolerance, nothing else exercised).
- **Planned, a guard on stored times** (TT6): a `--times` file from the workstation is kept in the repository, and `tests/test_suites.py` fails when a test whose stored time is over twice a tier's threshold sits below that tier and is not in the written list of exceptions (the six of TT2), when the summed comprehensive time passes a budget in `tests/unittest_suites.py`, or when more than a tenth of the tests are missing from the file. It reads stored numbers and times nothing itself, so it can run in `ci`.
- **The review of section 7 is repeated when the budget is passed**, for the areas that grew: tests are removed or moved, or the budget is raised here with the date and the reason. No review is made on a calendar.
