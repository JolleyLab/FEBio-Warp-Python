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
