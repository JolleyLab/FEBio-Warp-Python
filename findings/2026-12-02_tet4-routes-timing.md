# tet4 on the dedicated kernels against `warp.fem`: time per part

**Question.** Does the dedicated route of tet4 cost less than the `warp.fem` route, and where does
the run's time go?

**Answer.** The dedicated kernels assemble the tangent 6 to 14 times faster and evaluate the
residual 5 to 12 times faster, but the factorization is nearly all of the run on both devices, so
the whole run gains 3 to 20 percent. Same 30 iterations and the same displacement norm on both.

| Mesh | Device | Route | Wall (s) | Tangent (s) | Residual (s) | Factorization (s) |
| --- | --- | --- | --- | --- | --- | --- |
| n = 24: 15,625 nodes, 82,944 tet4 | GPU | dedicated | 11.5 | 0.08 | 0.05 | 12.0 |
| | GPU | `warp.fem` | 14.1 | 0.81 | 0.31 | 12.9 |
| | CPU | dedicated | 566 | 5.6 | 0.77 | 548 |
| | CPU | `warp.fem` | 588 | 33.8 | 4.1 | 545 |
| n = 40: 68,921 nodes, 384,000 tet4 | GPU | dedicated | 123 | 0.22 | 0.07 | 121 |
| | GPU | `warp.fem` | 127 | 3.0 | 0.83 | 121 |

Wall time is the middle of three runs; the parts are from a fourth run with `--timing`, which
synchronizes after each part, so a part can exceed the untimed wall time. n = 40 on CPU was stopped
after an hour in the factorization.

**Measured on.**

- Commit: `7951d46`
- Inputs: `tet4_block` refined to n cubes a side, each split into six tet4; neo-Hookean, bottom
  fixed, top pulled 0.3 in 10 steps; `tools/measure_newton.py`, `input` nonlinear settings, `auto`
  linear solver. The generator is not stored
- Device: Intel Core i9-9940X with `OMP_NUM_THREADS=4`; Quadro RTX 8000
- Versions: Warp 1.19.0, cuDSS 0.8.0.10 through nvmath-python 1.0.1, CuPy 14.2.0, NumPy 2.5.5,
  SciPy 1.18.1

**What would change it.** A faster factorization, which would make assembly a larger share; a
`warp.fem` route that stores point data.

**Where it is used.** `elements.md E6`, the dedicated route as tet4's default.
