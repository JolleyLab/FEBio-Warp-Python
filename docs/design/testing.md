# Test tiers and runs by area

First version, December 3, 2026. The tiers and the runner are built; the choice of the `ci` list and of the tests in `all` is open to review (section 6).

Decided December 4, 2026: before a merge, the comprehensive tier runs for the areas the change reaches (`--domain`), on CPU and, for code that runs on the device, on a GPU, and the whole tier for shared code or when unsure; the pull request states what ran.

Decided December 17, 2026 (Handoff BG5): a change to shared code (`assembly`, `analysis`, `solvers`, `io`, `output`) also runs the suite scoreboard on the CPU against the stored one before a merge (`tools/suite_scoreboard.py --compare references/febio_suite/scoreboard_cpu.json`), and the pull request says what it printed.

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

**`tools/run_tests.py`.** Standard library only. Sets the two environment variables before any test module is imported, loads by module (for an area) or by name (for `ci`), runs in one process, serially, and prints one header line (tier, areas, device, tests selected). `--list` prints each test with its lowest tier and the count per tier; `--times FILE` writes each test's seconds, outcome and the kernel modules added to Warp's cache while it ran. Exits non-zero on a failure, an error, or no test selected. `unittest discover` keeps working for quick, comprehensive and all.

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

Not moved, because no faster case of the same check exists (decision TT2): the `Parametric_Mitral` comparison with FEBio (154 s on the GPU, cuDSS only), the open mitral input to first contact (32 s, cuDSS), the three dynamic shell patches against FEBio (119 s, GPU only), the shell patch on spring chords (60 s, GPU only), and the quick reverse sweep of the fiber beam against differences of runs (24 s CPU, 41 s GPU).

## 5. What Actions no longer checks

Until this change Actions ran every quick and full test on CPU. It now runs 56: the repository checks (imports, links, the register of what goes past FEBio, the manifest) and one to three small tests per area, mostly agreement with FEBio on the smallest stored case. It no longer runs, on any pull request, the other 1,242 quick tests and the 78 above quick: among them the FEBio suite comparisons beyond six problems, the agreement with FEBio of every element, material and interface beyond the small case named for its area, the larger agreement problems, and the gradient checks beyond one or two per area. Those run when the author runs the comprehensive tier, and the pull request says where. Nothing runs them on a schedule (decision TT3).

## 6. Decision points

| # | Question | As built |
| --- | --- | --- |
| TT1 | Is the `ci` list the right one? | 56 tests, about two per area, 232 s cold on the workstation of section 3. If Actions is over budget: one material for the material-point test (about -100 s), one Krylov method for the linear solvers (about -20 s), drop the tet4 test (about -18 s) |
| TT2 | Move the five tests with no faster case of the same check to `all`? | Left where they are; listed in section 4 |
| TT3 | A scheduled run of quick or comprehensive, on a hosted or a lab runner | None. A merge that skips the local comprehensive run is caught by nothing |
| TT4 | Remove redundant tests | Section 7: nine removed after a review of the whole suite; the merges of tests that share a run are the next lever for quick-tier time; the first candidates |
| TT5 | `gpu.yml` still says "full tier" in a comment and runs `unittest discover` at quick | Not touched (it is the billed runner) |

## 7. Redundant tests removed

A review of every test file for checks that another test already makes (the same quantity, the same route, the same or a looser tolerance, nothing else exercised) removed nine tests:

- Seven duplicates: `test_run_path_fem`'s tet4 block against FEBio (also in `test_tet4_dedicated`, in `ci`); `test_tri3_pressure`'s `bk_tet4_pressure` (also in `test_tet4_dedicated`); a refusal of the augmented three-field solid in `test_run_path` (also in `test_three_field`); two coverage checks in `test_tet4_mass` and `test_tied` that other tests make first; `test_contact_potential`'s tape gradient of the pair kernel (covered by two tests of the same set-up); and `test_history_adjoint.DynamicRunsInFull` (the same problem and check as `DynamicRuns`).
- Two of the three every-scalar gradient tables of the truss laws (static and dynamic). The other entries of each array take the same kernels at another index; the quick rows now also difference the slack truss, the other branch of the tension-only and smooth laws, and check its exact zeros in a static step. The chord-tension table stays in `all`: it is the only check of the direct part for four laws.

And from `FEBIO_STRATEGY` of `test_febio_suite`, six contact problems (co26, co07, co41, sh28, co34, co47) that `test_tied` and `test_sliding_pair` compare with the same build and the same stored steps, iterations and norm. They still count as compared. The loop held their norm to 1e-10 and the per-file tests hold 1e-9; whether to tighten those is open. The loop now takes 45 s on CPU and 44 s on a P100, warm (207 and 173 before).

In the same change, `test_sensitivity_over_steps` was found to run its "static" quasi-Newton case as a dynamic one (the input is dynamic and the helper only ever set DYNAMIC). It now runs static, and passes on CPU and on a P100: the first test of a static quasi-Newton solve with its adjoint.

The changed files at the all level, on the workstation of section 3, warm: 157 tests, passed on CPU (387 s) and on a P100 with cuDSS (339 s, one skip).
