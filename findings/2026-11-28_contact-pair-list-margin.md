# A margin of 0.2 R_out on the smooth contact pair list: the closure in 77 s against 118 s

**Question.** On the mitral closure, each change of the contact pairs within `R_out` changed the
matrix pattern and cost a cuDSS analysis. If the pair list holds the pairs within `R_out` plus a
margin, kept while no point has moved half the margin, which margin is fastest?

**Answer.** 0.2 `R_out`: 192 analyses in place of 401, 77 s in place of 118 s. Larger margins spare
few more analyses and fill the matrix. Every run took the same 857 iterations and ended with the
same contact area, energy, pair count and largest displacement to the digits printed.

| Margin, in `R_out` | Pairs in the final list (3,249 within `R_out`) | Lists built / kept | Analyses | Factor and solve, per call | Whole run |
| --- | --- | --- | --- | --- | --- |
| 0 | 3,249 | 1,214 / 0 | 401 | 36 ms | 118 s |
| 0.05 | 4,799 | 377 / 837 | 315 | 35 ms | 86 s |
| 0.1 | 6,576 | 295 / 919 | 249 | 36 ms | 80 s |
| 0.2 | 10,956 | 226 / 988 | 192 | 38 ms | 77 s |
| 0.3 | 16,994 | 191 / 1,023 | 181 | 41 ms | 80 s |
| 0.5 | 42,461 | 161 / 1,053 | 161 | 68 ms | 113 s |

With FEBio's contact form and the same margin (its normal test `w_tol` applied at evaluation), the
same run kept its steps, iterations and end state, with 246 analyses in place of 1,643 and 249 s in
place of 299 s; that form keeps the margin off by default.

**Measured on.**

- Commit: `386b929`
- Inputs: the open mitral input (`P2Prolapse_Mitral`, 44,646 unknowns), smooth contact tier;
  248 steps, 963 linear solves; single runs with synchronized timers
- Device: Quadro RTX 8000, `"cudss"`, FP64
- Versions: Warp 1.19.0, cuDSS 0.8.0.10, nvmath-python 1.0.1

**What would change it.** A much cheaper cuDSS analysis; the lazy analysis (`"cudss-lazy"`).

**Where it is used.** `contact/in_run.py`, `SMOOTH_SKIN` 0.2 and `FEBIO_SKIN` 0;
`linear_solve.md`, section 6, "A pattern that only grows, and factors reused across solves".
