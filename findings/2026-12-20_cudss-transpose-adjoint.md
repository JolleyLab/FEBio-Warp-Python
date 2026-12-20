# The adjoint on cuDSS's transpose solve: the same gradient, no speed-up on the closure, not merged

**Question.** Does solving K^T lambda = dJ/du with cuDSS's transpose solve on the factors of K
(`CUDSS_SOLVE_MODE_TRANSPOSE`, set through nvmath-python's bindings) give the gradient of the
transposed matrix's path, and does it shorten the reverse sweep of the open mitral closure? Does
it work on factors of a matrix given in single precision?

**Answer.** The same gradient: the 161 gradients of the sweep agree to 3e-13. No speed-up: 26.1 and
24.4 s against 27.0 and 24.1 s, 159 analyses either way; the pattern is symmetric and the analyses
come from the contact. On FP32 factors it is as accurate as the normal solve on the same factors.

**Measured on.**

- Commit: `f2aafcd` (the code, measured before its commit on `2d2b911`)
- Inputs: `references/febio/originals/cardiofem/valve_pressurization/mitral_p2prolapse.feb`
  (44,646 unknowns, 254 steps), `build_system(..., **FEBIO_WARP)`, `linear_solver="cudss"`, FP64
  factors; the output is the soft contact area at the end (traction scale 1.33), as
  `examples/valve/closure_gradient.py`. One closure, then the sweep alternated, transposed matrix
  and transpose solve, twice each, alone on the card. FP32: the exact tangent of
  `se_patch_to_target` at a deformed state (657 unknowns, not symmetric), three right-hand sides,
  "cudss", "cudss-padded" and "cudss-lazy": without refinement 2.5e-6 to 7.7e-6 of the largest
  entry against the host solve of K^T (normal solve of K: 2.0e-6 to 1.1e-5), with one step
  1.7e-10 to 2.4e-9 (normal: 2.1e-10 to 3.0e-9)
- Device: Quadro RTX 8000
- Versions: Warp 1.20.1, cuDSS 1.0.0.35, nvmath-python 1.1.0

**What would change it.** A sweep whose tangents have a pattern that is not symmetric (K^T then
needed an analysis of its own, which the transpose solve saves); a sweep that kept Newton's
factors; a new cuDSS or nvmath-python release.

**The code.** Built on branch `mattjolley/cudss-transpose-adjoint` (`f2aafcd`, notes `4d0fd66`):
`cudss.transposed` sets `SOLVE_MODE` to `TRANSPOSE` through the bindings' configuration for the
solve and restores `NORMAL`, so the pinned settings read back; the refinement and the backward
error test run against the transpose of the held scaled matrix; refused with the COLAMD
reorderings; `adjoint.TRANSPOSE_SOLVE` chose it; `tests/test_cudss_transpose.py`. The whole
comprehensive tier at `4d0fd66` (`--require-data`, the FEBio test suite, the model
repository and cuDSS found) passed: CPU 2,281 tests, and on two Quadro RTX 8000 1,135 and
1,146. Kept as a closed pull request, not merged:
[JolleyLab/FEBio-Warp-Python#225](https://github.com/JolleyLab/FEBio-Warp-Python/pull/225).

**Where it is used.** The decision not to merge it (`linear_solve.md`, sections 4 and 6, decision
L5; `sensitivity.md`), and the conditions that reopen it (`open_questions.md`, "Held").
