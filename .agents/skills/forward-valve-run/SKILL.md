---
name: forward-valve-run
description: Use when running an application input (a valve or a device model) to the end with FEBio-Warp, for a result or a timing, and reporting it.
---

# Run an application input and report it

1. **Find the input.** Inputs of the FEBio model repository are not copied here: `FEBIO_MODEL_REPOSITORY` names the folder that holds `project_<n>/` as downloaded (`references/model_repository/README.md`). Where a stored reference records the input's hash, check it: `sha256sum INPUT.feb` against `input_sha256` in the reference.
2. **Look at the input first**: `uv run -m febio_warp inspect INPUT.feb`. It lists what is read, built and refused, and exits non-zero if the input cannot run.
3. **Choose the preset for the purpose of the run.**
   - **To compare with FEBio** (a stored reference, at the tolerances of `tests/test_model_repository.py`): FEBio's settings, `--preset febio`, or `--preset febio_4_13` for a reference made with FEBio 4.13.0 (what the references in `references/model_repository/` record in `febio.version`, and what the test runs).
   - **For a result or a timing of this code**: `--preset febio_warp`, the settings recorded as fastest (`docs/design/linear_solve.md`, section 6, and `docs/design/contact_in_run.md`). Its smooth contact is another contact model, so expect it to differ from FEBio by the order of a percent, not by the test's tolerances, and do not compare its step and iteration counts with FEBio's.

   Run on a GPU with the `gpu` extra installed (`tests/README.md`, "GPU runs"). Check first that cuDSS imports, as the test's `HAVE_CUDSS` does; without it a GPU run solves on one CPU core and takes many times longer:

   ```bash
   uv run python -c "import nvmath.bindings.cudss, cupy; print('cuDSS: yes')"
   ```

   ```bash
   uv run -m febio_warp run INPUT.feb --preset febio_warp --device cuda:0 --axial-force -o /some/scratch/folder/INPUT.xplt > /some/scratch/folder/run.out
   ```

   Pass `--axial-force` for an input with trusses (chords): it writes `INPUT_<part>_axial_force.dat` beside the plot file, which is how the chord forces are compared. The first lines of the output say which settings were chosen; keep them for the report. Write the plot file outside the repository.

   **Compare with the stored reference** with `tools/compare_with_reference.py`: the state count and last time, the displacement (largest, RMS, and the largest difference at the reference's nodes in percent of the largest) and, from the `*_axial_force.dat` files, the largest chord-force difference per part in percent of the part's largest. It measures what `tests/test_model_repository.py` holds for displacement and chord force; a reference's `log_data` and medians it does not compare, so for an input whose reference has them, the test is the comparison.

   ```bash
   uv run tools/compare_with_reference.py /some/scratch/folder INPUT.feb references/model_repository/project_<n>_<INPUT>.json
   ```

4. **For a timing or counts**, use `tools/measure_newton.py` (one line of JSON; `--save FILE.npz` keeps the state for a later comparison). Give it the preset as a run takes it (`--preset febio_warp`); its output lists every choice the system was built with (`choices`), for the report, and `--timing` adds `seconds_output`, the output of each converged state. Every line has `seconds_outside_solver` (the wall time less the factorizations and back-solves, which takes cuDSS's variance out of a comparison of the code around it), and `--set PATH=VALUE` sets a module constant of the package for the run, as in `tools/ab_sweep.py`. Warm Warp's kernel cache with a short run first (`--stop`), and do not quote the wall time of a run made with `--timing`.
5. **Before a new FEBio run of the input**, look for a stored reference (`references/model_repository/`) or a recorded result in the design notes: an application run in FEBio takes minutes to hours.
6. **Report**: the commit, the device and its model, the settings, whether the run completed and the end time it reached, steps and how many were retried (`grep -cE "failed.*retrying" run.out`: each line is a step cut back, with the reason, such as the R_out rule), iterations, wall time, and the quantities compared with their differences. Say what the comparison is against (a FEBio version or commit, or an earlier run here).
7. **A run made once and not held by a test is reported as such.** A comparison worth keeping becomes a test (`tests/test_model_repository.py` is the model), in the tier its time calls for (`AGENTS.md`, "Tests").
