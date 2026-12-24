# FEBio test suite survey

Reads the FEBio test suite (https://github.com/febiosoftware/TestSuite) and
records what each problem needs, so we can say which suite inputs FEBio-Warp
should be able to run as it grows. The suite itself is not copied into this repository.

| File | Purpose |
|---|---|
| `survey.py` | Classifies every input file in the suite by materials and tags its features |
| `coverage.json` | Output of `survey.py` at suite commit `986005f` |
| `held_reference.py` | Runs FEBio on a suite input with one change that is not its subject, and stores FEBio's results: `co42` with the two free components of its rigid body held |
| `co42_held.json` | Output of `held_reference.py`: times, iterations per step and displacements at six states, FEBio 4.13.0 (`tests/test_sticky.py`) |
| `application_matrix.json` | `tools/application_matrix.py table --json`: the public application inputs, each run with FP64 factors, with the kept analysis, three times, restarted, killed and restarted, and two with gradients against differences of runs. A record, not a gate |
| `scoreboard_cpu.json` | `tools/suite_scoreboard.py --json` on the CPU at `main` `7898c08`, suite commit `986005f` (December 17, 2026): 374 solid-module inputs, 97 runnable; 82 `counts`, 4 `norm`, 4 `differs`, 7 `unstored`. The `ma14` row is of December 24, 2026: `differs`, because the suite's norm has the coefficients of `Arruda-Boyce` that FEBio corrected since (deviations.md, row 8ab). The record that `--compare` checks a change to shared code against (docs/design/testing.md, section 8) |
| `scoreboard_gpu.json` | The same on a Quadro RTX 8000 with cuDSS: as on the CPU but `sh05`, `norm` (126 iterations against FEBio's 125; a count moves with round-off on a GPU) |
| `restart_sweep_cpu.json` | `tools/restart_sweep.py --json` on the CPU: every input of `references/small_problems` and every suite input the scoreboard runs, with at least four converged time steps, restarted at its middle State in a new process and compared with the uninterrupted run (docs/design/restart.md, section 13). A record, not a gate: its failures are findings |
| `restart_sweep_gpu.json` | The same on two Quadro RTX 8000 with cuDSS. Two rules are in it, and each row says which. Most rows (`rule` `gpu`) were made without the deterministic modes, at the tolerance of then: the input's dtol, counts within one. The 24 of them outside the present GPU rule were run again under it (`rule` `same`, `tolerance` 1e-12, with a `commit` of their own): 22 pass with difference zero. `mc_clip_valve_b` stops at time 0.014 with the modes and finishes without them: its path is decided by round-off. `mc_clip_chords` ran over 1800 s on a busy card, so it has no verdict |

```bash
git clone https://github.com/febiosoftware/TestSuite
python references/febio_suite/survey.py TestSuite --out references/febio_suite/coverage.json
```

The survey classifies by material only, and `coverage.json` was last written on November 24, 2026, with three
materials listed. Which suite inputs FEBio-Warp can run today is answered by its coverage report
(`python -m febio_warp inspect <input>`) and by `tests/test_febio_suite.py`.

When a material model is added to FEBio-Warp, add its FEBio type string to
`SUPPORTED_MATERIALS` in `survey.py` and re-run. See
[docs/design/verification.md](../../docs/design/verification.md).

`tools/suite_scoreboard.py` is the loop to work in when adding a feature the
suite exercises: it runs the coverage report over every solid-module input of
the suite, runs the runnable ones on the device named, and compares steps,
iterations and the solution norm with the suite's stored values. `--only dy01
sh10` runs a few, `--no-run` gives the coverage alone in seconds, and `--json
after.json --compare before.json` lists what a change moved. It is a tool, not
a test: the lists in the tests stay the record of what is verified. How a row
is classified is tested in `tests/test_suite_scoreboard.py`. A change to shared
code runs the compare against the stored scoreboard before a merge, and the
pull request says what it printed ([testing](../../docs/design/testing.md#8-how-much-to-run-and-when)).

The two scoreboards are rewritten when a change moves a row on purpose (a
feature makes an input runnable, a refusal is added), in the same pull
request, with the move named in it:

```bash
FEBIO_TEST_SUITE=/path/to/TestSuite uv run tools/suite_scoreboard.py --device cpu \
    --compare references/febio_suite/scoreboard_cpu.json --json references/febio_suite/scoreboard_cpu.json
```

`--compare` exits with 1 when an input that was runnable is refused, or one
whose norm agreed (`counts` or `norm`) no longer does; a move between
`counts` and `norm` is listed and is not an error.
