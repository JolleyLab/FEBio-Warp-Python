# References for inputs of the FEBio model repository

The open application models in the [FEBio model repository](https://repo.febio.org/modelRepo)
are public, and they are large, so they are not copied into this repository. This folder
holds, per input, a short record of what FEBio produced for it, and the script that makes it.

| Path | Contents |
|---|---|
| `make_reference.py` | Runs FEBio on an input and writes the reference. It records FEBio's output and checks nothing |
| `project_<number>_<input>.json` | The last state of FEBio's run: the displacement of every 50th node (102 nodes), the largest and the root mean square displacement over all nodes, the axial force of every truss, the number of states, FEBio's iteration count, its version and build, and the hash of the input |

```bash
FEBIO_BIN=/path/to/febio4 uv run references/model_repository/make_reference.py /path/to/project_153/Parametric_Mitral.feb --project 153 --build "description of the build"
```

A reference is valid only for the input whose hash it carries. The tests that use one read the
input from the folder named in `FEBIO_MODEL_REPOSITORY` (the folder that holds `project_153/`,
with the files as downloaded) and are skipped without it, or when the file there has another hash.

| Reference | Input | Compared in |
|---|---|---|
| `project_153_Parametric_Mitral.json` | `Parametric_Mitral.feb` of project 153, "Atrioventricular valve chordae branching" (Mangine, Laurence et al., Annals of Biomedical Engineering 2026, doi 10.1007/s10439-026-04310-7): 4,820 quad4 shells (isotropic Lee-Sacks), 144 `linear truss` chords in two parts, pressure, mass damping on the leaflets and, through a part list, on the chords, `contact potential`, one dynamic step of 100 time steps. FEBio 4.13.0 from source at `e4df3f8` (GCC 11.5, no MKL, skyline solver, one thread) | `tests/test_model_repository.py` |
