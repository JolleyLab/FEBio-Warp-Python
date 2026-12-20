# FP32 cuDSS factors: 3 to 11 % faster with one refinement, for exploration only

**Question.** What do FP32 factors of a scaled copy of the matrix, with FP64 residual, refinement and
backward error test, gain on the applications, and what thresholds should the test use?

**Answer.** With one refinement, 3 to 11 % faster than FP64 (fastest runs; 5 to 16 % without), the
same counts, end displacements within 2e-13. The backward error test does not bound the forward
error (20 % on a thin shell of condition about 1e8), so FP32 stays for exploration. `refine="auto"`
was not faster than FP64 (about 4 % slower than `fp64-lazy` on Parametric_Mitral).

| Application | FP64 (s) | FP32, 1 refinement | FP32, none | Largest row-wise error: none / 1 step |
| --- | --- | --- | --- | --- |
| Parametric_Mitral | 17.2 | 16.7 | 15.4 | 5.2e-7 / 2.3e-12 |
| P2Prolapse_Mitral | 42.1 | 37.9 | 35.4 | 5.2e-7 / 1.1e-11 |
| Dilation_Mitral | 57.6 | 51.2 | 49.1 | 2.8e-6 / 5.6e-11 |
| tv_small_deploy | 13.0 | 12.5 | 12.3 | 4.1e-5 / 2.1e-8 |

The thresholds (`FP32_ROWWISE_TOL` 1e-4 after a refinement, `FP32_ROWWISE_TOL_UNREFINED` 1e-3)
sit above the largest errors of these 4,560 solves and decades below a singular solve's 1. The
refinement's contraction was at most 2.6e-3 on every solve of the four (0.28 to 0.64 on the shell),
which set `CONTRACTION_TOL` at 0.1. Four of 36 timed runs were 1.5 to 2.7 times slower than the
others of their arm, so the fastest run is the figure.

**Measured on.**

- Commit: `67aae47` (errors), `5412e91` (timing, host quiet), `8f79977` ("auto")
- Inputs: the four applications, `febio_warp` preset, `"cudss"`; one warm round, then three
  interleaved rounds, the card alone
- Device: Quadro RTX 8000
- Versions: cuDSS 1.0.0, nvmath-python 1.1.0, Warp 1.20.1

**What would change it.** Larger models, where the factorization is a larger part of a step; a
cuDSS release with faster single-precision factorization.

**Where it is used.** `cudss.FP32_ROWWISE_TOL`, `FP32_ROWWISE_TOL_UNREFINED`, `CONTRACTION_TOL`;
the presets `fp32-copy-fp64-refine` and `fp32-copy-fp64-auto`; `linear_solve.md`, section 6,
"FP32 factors" and "Automatic refinement".
