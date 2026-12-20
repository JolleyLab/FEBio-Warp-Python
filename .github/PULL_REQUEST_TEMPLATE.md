## What does this change, and why?

<!--
Describe the problem or need and the approach. Link the design note in
docs/design/ if there is one. Use "Closes #123" only if merging this pull
request fully resolves the issue; otherwise "Part of #123".
-->

## Validation

<!--
Say how the change was checked, in enough detail that a reviewer can repeat it.
-->
- Tests added or changed:
- FEBio reference (input file, quantity compared, tolerance, FEBio version), or N/A:
- The header line of each run that counts (tier, areas, device, tests, commit and test data, from a run with `--require-data`; see docs/design/testing.md, section 8), and for shared code what the scoreboard compare printed. One line per run; say so clearly if no GPU was used. GitHub Actions runs only the `ci` tier:

## Checklist

- [ ] I have read the [contributing guide](https://github.com/JolleyLab/FEBio-Warp-Python/blob/main/CONTRIBUTING.md).
- [ ] `uvx pre-commit run --all-files` passes.
- [ ] The comprehensive tier for the areas this change reaches (the whole tier for shared code) passed locally: `uv run tools/run_tests.py --tier comprehensive --require-data --domain ...` on CPU, and with `--device cuda:0` for code that runs on the device (stated above with the hardware).
- [ ] If this changes what a design note says, the note is updated; open design questions are in its decision points, not only in this pull request.
- [ ] The change is focused, and every commit is signed off (`git commit -s`).
