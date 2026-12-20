# Warp's CG against cuDSS on shells: cuDSS ten to sixteen times faster; CG better on a compact solid

**Question.** On shell models of the valve kind, how do Warp's CG with the diagonal preconditioner,
SciPy's sparse LU on the host and cuDSS on the device compare, and where does a Krylov method win?

**Answer.** On shells cuDSS was ten to sixteen times faster than CG, which needed about 565
iterations per solve; the methods agree to 3e-13. On a compact solid of a million unknowns CG was
faster and cuDSS's factors took tens of GiB. So a direct solve on the device carries the shell
runs, and Krylov methods are kept for large solids (L2).

| Model | Unknowns | Dense host solve | CG, diagonal | Sparse LU, host | cuDSS |
| --- | --- | --- | --- | --- | --- |
| Static patch, 1,863 quad4 shells on four chord springs, 53 solves | 11,604 | 4.5 min | 20 s, 565 iterations a solve | 21 s | 1.9 s |
| The same patch, dynamic, 50 solves | 11,604 | | 18 s, 567 iterations | | 1.7 s |
| The open mitral input without contact, dynamic, 200 steps, 800 solves | 44,646 | | 380 s | | 24 s |

On a thin plate of hex8 standing in for a shell, 150,000 unknowns: cuDSS 0.9 s for the analysis
once and 0.1 to 0.2 s a factorization, where CG with the diagonal preconditioner took 20,000
iterations and Warp's `FSAI` 6,500. On a compact solid of a million unknowns: a factorization 42 to
82 s and 26 to 37 GiB, CG 2.2 s. The mass term of a dynamic step did not lower CG's count on the
patch. cuDSS's `SPD` type returned NaN on an indefinite matrix without raising, and `GENERAL` solved
it, so `GENERAL` is used.

**Measured on.**

- Commit: not recorded (before `017e344`, which recorded the table)
- Inputs: as in the table; whole-run wall times, single runs
- Device: Quadro RTX 8000
- Versions: Warp 1.19.0, cuDSS 0.8.0 through nvmath-python 1.0.1, FP64

**What would change it.** A preconditioner that suits thin shells (`FSAI` or block Jacobi studied,
`linear_solve.md`, section 8); much larger shell models.

**Where it is used.** `linear_solve.md` L1 and L2, and section 4; the default `"auto"`, cuDSS on a GPU.
