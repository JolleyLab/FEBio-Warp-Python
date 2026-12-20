# A low-rank correction for blocks outside the analysed pattern: few analyses saved, a few percent of the closure

**Question.** On the open mitral closure, if the factors were kept on the analysed pattern and the
nonzero blocks outside it carried by a Woodbury correction (a solve with k right-hand sides per
factorization), how many analyses would go, and what would it save (question 14 of
`docs/design/open_questions.md`)?

**Answer.** Allowing a correction of rank 48 (144) cuts the closure's analyses from 92 to 63 (44) and
the reverse sweep's from 85 to 53 (42). With an analysis at 44 to 60 ms and k columns at 11 ms for 48
and 31 ms for 144, the estimated net saving is about 1 to 5 s of a 54 s closure and 1.5 s of a 24 s sweep.

**Measured on.**

- Commit: `f2aafcd` (branch `mattjolley/cudss-transpose-adjoint`; the closure part does not depend on it)
- Inputs: `references/febio/originals/cardiofem/valve_pressurization/mitral_p2prolapse.feb`
  (44,646 unknowns, 262,278 blocks, 254 steps), `build_system(..., **FEBIO_WARP)`,
  `linear_solver="cudss-lazy"`, FP64; the reverse sweep of the soft contact area at the end, as
  `examples/valve/closure_gradient.py`. A probe on `LazyCudssSolver._load` recorded, for every
  matrix, the nonzero blocks outside the pattern of each policy and their distinct block rows R and
  columns C, rank k = 3 min(|R|, |C|); a policy keeps its pattern while k <= r_max and analyses
  anew on the matrix's own pattern above it (r_max 0 is "cudss-lazy" itself). Nothing was solved
  with a correction: the costs are estimates from the timings below.
- Counts. Closure, 315 matrices: r_max 0, 12, 48, 144, 288, 576: 92, 82, 63, 44, 37, 26 analyses;
  matrices that would carry a correction 0, 26, 81, 132, 157, 185, median k 12, 21, 72, 90, 180.
  Reverse sweep, 254 matrices: 85, 74, 53, 42, 33, 22 analyses; corrections 0, 19, 74, 103, 125,
  150, median k 9, 24, 39, 81, 204. The rank a correction would have needed at each analysis of
  "cudss-lazy": median 30 and 32, 90th percentile 99 and 83, largest 174 and 270.
- Timings (cuDSS `plan()` only, and `back_solve_many` with the backward error test, best of 3, on a
  tangent of the same input): an analysis 44 ms, a factorization 20 ms; 1, 12, 48, 144, 288, 576
  and 1,152 columns 1.6, 4.2, 11.2, 30.9, 65.1, 133 and 269 ms. Means in the runs: 60 ms per
  analysis in the sweep and 171 ms in the closure, which ran while other processes loaded the
  host; the analyses of the closure took 15.7 s of its 54 s.
- Device: Quadro RTX 8000
- Versions: Warp 1.20.1, cuDSS 1.0.0.35, nvmath-python 1.1.0

**What would change it.** An input whose patterns change by more blocks per analysis, or whose
analysis is dearer against a solve (larger models); a faster k-column solve; the extra work per
back-solve and the nonsingularity of the matrix on the kept pattern, neither measured here.

**Where it is used.** Shelved: the correction is not built (`linear_solve.md`, section 6, "Lazy
analysis and the neighbour pattern"; question 14 of `open_questions.md`). Reopen only if later
timings show the analyses that contact causes above about 25 % of the closure's time, with
back-solves measured as cheap.
