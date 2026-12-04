---
name: forward-valve-run
description: Use when running an application input (a valve or a device model) to the end with FEBio-Warp, for a result or a timing, and reporting it.
---

# Run an application input and report it

1. **Find the input.** Inputs of the FEBio model repository are not copied here: `FEBIO_MODEL_REPOSITORY` names the folder that holds `project_<n>/` as downloaded (`references/model_repository/README.md`). Where a stored reference records the input's hash, check it: `sha256sum INPUT.feb` against `input_sha256` in the reference.
2. **Look at the input first**: `uv run -m febio_warp inspect INPUT.feb`. It lists what is read, built and refused, and exits non-zero if the input cannot run.
3. **Run with the settings recorded as fastest** (`docs/design/linear_solve.md`, section 6, and `docs/design/contact_in_run.md`), on a GPU with the `gpu` extra installed (`CONTRIBUTING.md`, "Writing and running tests"; `python -c "import nvmath.bindings.cudss"` checks it):

   ```bash
   uv run -m febio_warp run INPUT.feb --preset febio_warp --device cuda:0 -o /some/scratch/folder/INPUT.xplt
   ```

   The first lines say which settings were chosen; keep them for the report. Write the plot file outside the repository; add `--axial-force` where the input has trusses (chord forces).

   To compare with a stored FEBio reference, run with FEBio's settings instead (`--preset febio_4_13` for a reference of FEBio 4.13.0, `--preset febio` otherwise): the smooth contact of `febio_warp` is another contact model, and its step and iteration counts are not comparable with FEBio's. `tests/test_model_repository.py` shows what to compare and how.
4. **For a timing or counts**, use `tools/measure_newton.py` (one line of JSON; `--save FILE.npz` keeps the state for a later comparison). It has no `--preset`: give it the preset's settings as its own flags, read from where the preset is defined (`FEBIO_WARP` and `PRESETS` in `src/febio_warp/analysis/choices.py`, each value with its reason in `CHOICES`; `uv run python -c "from febio_warp.analysis.choices import FEBIO_WARP; print(FEBIO_WARP)"` prints them), not from a copy here, and say in the report which flags were used. Warm Warp's kernel cache with a short run first (`--stop`), and do not quote the wall time of a run made with `--timing`.
5. **Before a new FEBio run of the input**, look for a stored reference (`references/model_repository/`) or a recorded result in the design notes: an application run in FEBio takes minutes to hours.
6. **Report**: the commit, the device and its model, the settings, whether the run completed and the end time it reached, steps (and how many were retried), iterations, wall time, and the quantities compared with their differences. Say what the comparison is against (a FEBio version or commit, or an earlier run here).
7. **A run made once and not held by a test is reported as such.** A comparison worth keeping becomes a test (`tests/test_model_repository.py` is the model), in the tier its time calls for (`AGENTS.md`, "Tests").
