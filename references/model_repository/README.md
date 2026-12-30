# References for inputs of the FEBio model repository

The open application models in the [FEBio model repository](https://repo.febio.org/modelRepo)
are public, and they are large, so they are not copied into this repository. This folder
holds, per input, a short record of what FEBio produced for it, and the script that makes it.

| Path | Contents |
|---|---|
| `make_reference.py` | Runs FEBio on an input and writes the reference. It records FEBio's output and checks nothing |
| `../../tools/compare_with_reference.py` | Compares a run of FEBio-Warp with a reference here, at the last state: displacement and chord force (not `log_data`) |
| `project_<number>_<input>.json` | The last state of FEBio's run: the displacement of every 50th node (102 nodes), the largest and the root mean square displacement over all nodes, the axial force of every truss, the number of states, FEBio's iteration count, its version and build, and the hash of the input. Where the input asks for log data of `s1`, `E1` or `contact area`, their median and 95th percentile (or the value of the surface) at the last state. Where FEBio ran an edited copy (`--reuse --ran`), that copy's hash and a note of the edit |

```bash
FEBIO_BIN=/path/to/febio4 uv run references/model_repository/make_reference.py /path/to/project_153/Parametric_Mitral.feb --project 153 --build "description of the build"
```

`--suffix` adds to the name, for a second FEBio build of an input that has a reference.

A reference is valid only for the input whose hash it carries. The tests that use one read the
input from the folder named in `FEBIO_MODEL_REPOSITORY` (the folder that holds `project_153/`,
with the files as downloaded) and are skipped without it, or when the file there has another hash (line endings aside).

A reference may be read from a run FEBio made earlier (`--reuse --work FOLDER`, with FEBio's
`run.log`, `run.xplt` and log data files in the folder). If that run was of an edited copy of
the input, `--ran` names the copy and `--note` says what was edited; this is for edits that
change how FEBio iterates and not the problem solved, such as `tangent_scale`.

| Reference | Input | Compared in |
|---|---|---|
| `project_153_Parametric_Mitral.json` | `Parametric_Mitral.feb` of project 153, "Atrioventricular valve chordae branching" (Mangine, Laurence et al., Annals of Biomedical Engineering 2026, doi 10.1007/s10439-026-04310-7): 4,820 quad4 shells (isotropic Lee-Sacks), 144 `linear truss` chords in two parts, pressure, mass damping on the leaflets and, through a part list, on the chords, `contact potential`, one dynamic step of 100 time steps. FEBio 4.13.0 from source at `e4df3f8` (GCC 11.5, no MKL, skyline solver, one thread) | `tests/test_model_repository.py` |
| `project_153_Parametric_Mitral_febio_dev.json` | The same input run by FEBio develop at `32f11dd1` (GCC 11.5, MKL Pardiso, 8 threads): 598 time steps and 7,402 iterations, against 550 and 7,068 with 4.13.0. The two references differ by 0.07 percent of the largest displacement at the reference's nodes, and by 0.41 and 0.07 percent of the largest chord force of each part. FEBio develop at `a2a2bdac` gives the same step times, iterations and last state as `32f11dd1` | `tests/test_model_repository.py`, on the preset (`FEBIO_WARP`) |
| `project_134_Dilation_Mitral.json` | `Dilation_Mitral.feb` of project 134, the mitral repairs of Aslan et al. (arXiv 2509.22865): step 1 of the edge-to-edge clip, 7,230 quad4 shells (isotropic Lee-Sacks), 95 spring chords, three rigid clip bodies, `contact potential` and `sticky`, one dynamic step to time 0.01. FEBio develop at `a2a2bdac` (GCC 11.5, MKL Pardiso, 8 threads), December 3, 2026, read from that run: FEBio ran a copy with `tangent_scale` 1 in place of 10 (the record's `ran`) | `tests/test_model_repository.py` |

Inputs read without a FEBio reference here yet (the record and the test come with their first run):

| Input | SHA-256 | |
|---|---|---|
| `project_152/sensitivity_baseline_sim.feb` | `0fb8ffde8683b19fb5a1f7f6606f43b24b034740dc51821f6057603bf31ae157` | Project 152, "TPVR RVOT Sensitivity Analysis and Transannular Patch Positioning" (Maheshwari, Wu et al., arXiv 2601.05410): 93,986 nodes; two tri3 crimp tubes, a `linear-beam` frame on line2, a vessel of uncoupled HGO on hex8 and penta6 with axes per element; three dynamic steps with `edge-to-surface sliding contact`. Handoff AD |
| `project_152/pericardial_patch_location_1_stiffness_1.feb` | `76c70b2d9a578c896baf2689358e73b37962df8eaef159bf7ab4f76cb0536e75` | The same with a patch of `isotropic elastic` |
| `project_152/pericardial_patch_location_2_stiffness_1.feb` | `6b5fec82cec72ba44ba9239a919ae7c1dfca37f9b2e2b623548d0b7c165a71f8` | The patch at its second location |
