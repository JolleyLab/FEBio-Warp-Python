# cuDSS's matching off: analyses in half the time, valve runs 19 to 23 % faster, the same counts

**Question.** With every cuDSS setting pinned and the matrix scaled before each analysis, what does
turning cuDSS's matching off (`MATCHING_ALG` `NONE` in place of cuDSS 1.0's `AUTO`) cost or save?

**Answer.** With it off the analyses take about half the time and the valve runs 19 to 23 % less;
steps, iterations, factorizations and back-solves are the same in both arms and the end
displacements agree to ten digits. The default became `NONE`.

| Input | Wall, on → off (s) | Analysis, on → off (s) | Analyses |
| --- | --- | --- | --- |
| Parametric_Mitral | 22.5 → 18.2 (−19 %) | 8.3 → 4.1 | 113 |
| P2Prolapse_Mitral | 57.0 → 44.8 (−21 %) | 23.5 → 11.7 | 210 |
| Dilation_Mitral | 98.0 → 75.5 (−23 %) | 48.8 → 27.0 | 396 |
| tv_small_deploy | 14.2 → 13.0 (−9 %) | 3.1 → 2.0 | 121 |

On the small inputs of `references/small_problems` the counts that differed between the arms stayed
within the spread from run to run. With the matching off an analysis made on a singular matrix
serves the regular matrices of its pattern, so a failed time step attempt keeps its solvers: one
analysis fewer per failed attempt (Dilation_Mitral 396 analyses to 147, 74.4 s to 56.1 s; the solvers kept over a failed attempt:
`9a25aad`, three runs each).

**Measured on.**

- Commit: `c049ec9`
- Inputs: the four applications above, `febio_warp` preset, `linear_solver="cudss"`, FP64;
  `tools/measure_newton.py`, medians of three runs
- Device: Quadro RTX 8000
- Versions: Warp 1.20.1, cuDSS 1.0.0, nvmath-python 1.1.0

**What would change it.** A model with a structurally zero diagonal (true Lagrange multipliers),
which the matching protects; a cuDSS release whose analysis changes.

**Where it is used.** `cudss.MATCHING`; `linear_solve.md`, section 2, "Pinned cuDSS settings", and
section 6, "Every cuDSS setting is pinned".
