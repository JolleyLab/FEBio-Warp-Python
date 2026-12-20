# Newton strategy and tangent on a GPU: the input's BFGS with the exact tangent is fastest on the closure

**Question.** On the application inputs, how do full Newton, the input's quasi-Newton strategy and
reused factors compare, with FEBio's tangent (`tangent_scale`) and the exact one?

**Answer.** On the mitral closure the input's BFGS with the exact tangent took 52 s, full Newton
75 s and FEBio's path (BFGS, `tangent_scale` 10) 93 s, since the scaled tangent costs about ten
iterations a step and the stepper takes 469 steps for about 250. Reused factors were not faster.

| `P2Prolapse_Mitral` to 0.02 | Wall (s) | Steps | Iterations | Factorizations | Analyses |
| --- | --- | --- | --- | --- | --- |
| `"newton"`, `"exact"` | 75.1 | 245 | 815 | 915 | 166 |
| `"input"`, `"febio"` (FEBio's path) | 92.6 | 469 | 4,663 | 604 | 198 |
| `"input"`, `"exact"` | 52.2 | 254 | 1,567 | 315 | 166 |
| `"reuse"` | 80.1 | 245 | 815 | 494, and 421 reused | 162 |

On `FINESSE_HLHS.feb` (project 137, 100 steps; `tangent_scale` 1) BFGS took 27.9 s against 31.1 s
for full Newton and 32.2 s with reused factors: half the time there is in residual evaluations.

**Measured on.**

- Commit: `c58038c`
- Inputs: `P2Prolapse_Mitral.feb` (44,646 unknowns, smooth contact form), `FINESSE_HLHS.feb`;
  `tools/measure_newton.py`, means of five runs
- Device: Quadro RTX 8000, `"cudss"`, FP64
- Versions: Warp 1.19.0, cuDSS 0.8.0.10, nvmath-python 1.0.1

**What would change it.** A closure that does not converge with the exact tangent; models several
times larger, where a factorization costs more against a Krylov iteration.

**Where it is used.** The `febio_warp` preset's `material_tangent="exact"`; models of our own set
`tangent_scale` to 1 (`analysis/choices.py`); `linear_solve.md`, section 6, "Strategies measured
on a GPU", and L6.
