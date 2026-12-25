# The linear solvers

Which linear solver a run uses, what happens in a solve, and what each option changes. On a GPU the
solver is NVIDIA cuDSS, and most of the options are about the work it does and the work around it.
The values, flags and refusals of every key are in the [solver options](solver_options.md); why it
is built so, with the thresholds and the decisions, is in the [design
note](design/linear_solve.md). The speeds are in the documents linked under each approach, not
here. They are our measurements, and what is said of cuDSS is our reading of a library that its
developers know far better than we do; corrections are welcome.

- [Which solver](#which-solver)
- [The linear presets](#the-linear-presets)
- [The steps of a cuDSS solve](#the-steps-of-a-cudss-solve)
- [What every cuDSS solve has](#what-every-cudss-solve-has)
- [Exact, exploration only, and gradients](#exact-exploration-only-and-gradients)
- The approaches on cuDSS: [`fp64`](#fp64-the-default), [`fp64-lazy`](#fp64-lazy-fewer-analyses),
  [`fp64-lazy-symmetric`](#fp64-lazy-symmetric-ldlt), [`fp32-refine1`](#fp32-refine1-fp32-factors-one-refinement),
  [`fp32-auto`](#fp32-auto-refined-to-an-error-estimate),
  [`fp32-stagnation-symmetric`](#fp32-stagnation-symmetric-refined-until-it-stops-improving),
  [`fp32-refine0-gated`](#fp32-refine0-gated-small-blocks-left-out),
  [`contact_pattern` near](#contact_pattern-near-over-a-lazy-preset),
  [methods without a preset](#other-cudss-methods), [pivoting](#pivoting)

## Which solver

Asked for with `--linear-solver`, or by a linear preset, which sets the solver and its options in one
word (`--linear-preset`).

| Solver | What it is | Use it for |
| --- | --- | --- |
| `auto`, the default | A direct solver that suits the device: `cudss` on a GPU where cuDSS is installed, `direct` elsewhere. On a GPU without cuDSS a warning says that the solve is on the CPU | Every run, unless there is a reason below |
| `direct`, also named `sparse` | SciPy's sparse LU on the CPU, in FP64. From a GPU run the matrix goes to the host and back at each solve | Runs without a GPU; a check on cuDSS |
| `cudss`, `cudss-lazy`, `cudss-padded`, `cudss-reuse` | cuDSS on the GPU. They differ in when the pattern is analysed again and the matrix is factored again; the rest of this page | Runs on a GPU |
| `cg`, `bicgstab`, `gmres` | Warp's iterative methods with a diagonal preconditioner, on the device of the run. No factors, so little memory. `cg` is for a symmetric positive definite matrix | Large compact solids. On thin shells they need hundreds of iterations a solve, and cuDSS was many times faster ([finding](../findings/2026-11-27_cg-against-cudss.md)) |
| A name of your own | A solver added with `warp_linear.register` ([design](design/linear_solve.md#a-solver-of-ones-own)) | A package built on this one |

A solver asked for by name is never replaced by another: where it is not installed, or cannot run
on the device, the run is refused. A solve that fails numerically is a failed step, and the time
stepper cuts the step. No solver uses a dense matrix. FEBio, as our references are built, solves
with a sparse direct solver too, MKL Pardiso, on the CPU.

## The linear presets

Named with `--linear-preset NAME`, or `linear_preset` in a run file. cuDSS analyses the pattern of the
matrix, factors the matrix, and back-solves ([the steps](#the-steps-of-a-cudss-solve)); the table says how
each preset changes that. The keys each one sets are in the [solver options](solver_options.md#presets).

| Linear preset | New cuDSS analysis | cuDSS factors | Work around cuDSS | Use it for | Accuracy, gradients |
|---|---|---|---|---|---|
| `fp64` (default) | At every change of pattern | FP64 LU | None added | Results to report. On a CPU: SciPy's sparse LU | Exact; gradients allowed |
| `fp64-lazy` | Only when contact adds a nonzero block outside the pattern last analysed | FP64 LU | Pads the pattern of edge contact with zero blocks on neighboring facets | The same results, faster where contact changes often | Exact; gradients allowed |
| `fp64-lazy-symmetric` | As `fp64-lazy` | FP64 LDL^T | Also checks that the matrix is symmetric | Large models with a symmetric stiffness | Exact; gradients allowed |
| `fp32-refine1` | As `fp64-lazy` | FP32 LU | One refinement step: FP64 residual, second back-solve | Speed on GPUs with low FP64 throughput | Exploration only; no gradients |
| `fp32-auto` | As `fp64-lazy` | FP32 LU; FP64 for the rest of the run if refinement stalls | Refines until the estimated error is within a tolerance | FP32 with its accuracy guarded; not for speed | Exploration only; no gradients |
| `fp32-stagnation-symmetric` | As `fp64-lazy` | FP32 LDL^T; FP64 for a solve whose refinement stalls, and for a time step that keeps failing | Refines until the error stops improving; checks symmetry | Large models with a symmetric stiffness | Exploration only; no gradients |
| `fp32-refine0-gated` | Only when the blocks outside the pattern are not small against what contact added | FP32 LU (LDL^T with `-symmetric`) | Leaves the small blocks out; also pads with the previous pattern; no refinement | Screening many forward runs; check the end state against `fp64` | Exploration only; no gradients |

Every preset but `fp64` pads edge contact as `fp64-lazy` does; `--contact-pattern near` over one of them
[pads it further](#contact_pattern-near-over-a-lazy-preset). What "exact" and "exploration only" mean
is [below](#exact-exploration-only-and-gradients).

## The steps of a cuDSS solve

Newton's method solves K x = b, K the tangent. FEBio's quasi-Newton strategies solve several times
on one factorization. cuDSS does steps 4 to 6; the rest is this package.

| Step | What it does | How often | Options that change it |
| --- | --- | --- | --- |
| 1. Assemble | The tangent in 3x3 blocks. The structure's block pattern is fixed; contact adds and removes blocks | Every new tangent | `contact_pattern` adds zero blocks |
| 2. Match the pattern | Compares the matrix's pattern with the one analysed, and decides whether the analysis can stay | Every new tangent | `linear_solver`, `analysis_gate`, `pattern_pad`, `constrained_rows` |
| 3. Scale | Equilibrates the matrix in FP64; with FP32 factors, copies it to FP32 | Every analysis and factorization | `factor_dtype` |
| 4. Analysis | Reordering and symbolic factorization: finds an elimination order and the fill, from the pattern | Only at a new pattern | Those of step 2, `nd_nlevels` |
| 5. Factorization | The numbers: LU, or LDL^T of the lower triangle | Every new tangent | `factor_dtype`, `symmetric`, `pivot` |
| 6. Back-solve | The solution from the factors | Every right-hand side, and once more for each refinement step | |
| 7. Refine | Solves again for the FP64 residual, and adds the correction | After every back-solve, where asked | `refine`, `stagnation_fp64_after` |
| 8. Test | Checks the solution row by row in FP64 | Every solve | |

An analysis costs more than a factorization, and a factorization far more than a back-solve
([finding](../findings/2026-12-20_woodbury-out-of-pattern.md)). So where contact changes the
pattern often, the analyses dominate and the lazy options pay; where they are rare and the model is
large, the factorization dominates, and LDL^T and FP32 factors can pay.

## What every cuDSS solve has

No preset changes these. The list, with the names in the code, is under
[Always on](solver_options.md#always-on).

- **Pinned settings.** The cuDSS settings that shape a solve are set before each analysis, at cuDSS 1.0.0's default
  except the matching, so a solve does not depend on the release installed
  ([table](design/linear_solve.md#pinned-cudss-settings)).
- **Matching off**, where cuDSS 1.0's default is `AUTO`. The analysis then depends on the pattern
  alone, and takes much less time ([finding](../findings/2026-12-19_cudss-matching-off.md)).
  Set `cudss.MATCHING = "AUTO"` for a matrix with a structurally zero diagonal (true Lagrange
  multipliers), which this package does not build today.
- **Scaling.** The matrix is equilibrated before it is factored, which does for small pivots what the
  matching's scaling did ([design](design/linear_solve.md#every-factored-matrix-is-scaled-first)).
- **Backward error test.** With FP64 factors, a solution that fails or nearly fails is refined once
  on the same factors and tested again. With FP32 factors the limit is looser and the test does not
  refine by itself, except with `refine="stagnation"`, which is tested as FP64 is. A solution that still
  fails is refused, and Newton cuts the step
  ([design](design/linear_solve.md#every-direct-back-solve-is-tested)).
- **Deterministic mode off**, cuDSS's default: two runs can differ in the last digits. For runs that
  should repeat, set `cudss.DETERMINISTIC = True` and Warp's deterministic mode as well, since Warp's
  sums vary too. cuDSS's mode solves one right-hand side at a time
  ([design](design/linear_solve.md#repeatability-from-run-to-run)).

## Exact, exploration only, and gradients

**Exact** here means that cuDSS factors the assembled tangent itself, in FP64. The `fp64` presets are
exact, and their results can be reported.

**Exploration only** means that the factors are FP32, or that small blocks were left out of the
matrix. Newton's residual stays in FP64 and complete, so a run still converges to the same equations
within its tolerances. The backward error test does not bound the error of the solution on an
ill-conditioned tangent, such as a thin shell's ([FP32 factors](design/linear_solve.md#fp32-factors)).
Do not report such a result.

**Gradients** are safe with `direct` and with the three `fp64` presets. They are refused on FP32
factors with any refinement, with a gate above 0, and with a pivoting other than `AUTO`: no Newton
iteration follows to correct them. The adjoint factors the transposed exact tangent anew, with LU
in FP64 unless it is told otherwise, also after a run with LDL^T. A run with an iterative or added
solver is not recorded as fit for a gradient, since it is not known to be a direct solve.

## fp64: the default

The solve of a run without a preset: `linear_solver="auto"`, `contact_pattern="pairs"`.

- **Does:** on a GPU, `cudss`: a new analysis whenever the pattern differs from
  the last, even by zero blocks; FP64 LU; one back-solve. On the CPU, `direct`.
- **Pays:** the reference for the others. Runs without a GPU.
- **Refuses:** nothing beyond the backward error test.
- **More:** [Which solver](#which-solver).

## fp64-lazy: fewer analyses

`linear_solver="cudss-lazy"` with `contact_pattern="neighbours"`.

- **Does:** keeps the analysis while every block outside its pattern is zero, as for a contact pair
  that is listed but does not press. A nonzero block outside forces an analysis of the matrix's own
  pattern, so the factors do not grow with the history of the contact. The `"neighbours"` pattern
  adds zero blocks over the facets around each pressing point's facet, so that a slide to the next
  facet stays inside. It applies to edge-to-surface sliding contact only; other models have the lazy
  analysis alone.
- **Leaves unchanged:** the matrix, the run and the gradient. Only zero blocks are added or left out.
- **Pays:** where contact changes the pattern often. The wider pattern costs some fill, and with a
  solver other than `"cudss-lazy"` it is only fill.
- **Refuses:** a run on the CPU or without cuDSS, as every preset below does.
- **More:** [design](design/linear_solve.md#lazy-analysis-and-the-neighbour-pattern);
  [finding on valves and model repository project 152](../findings/2026-12-07_cudss-lazy-neighbours.md),
  measured against `"cudss"` on cuDSS 0.8; [finding on three GPUs](../findings/2026-12-21_linear-presets-mitral-gpus.md),
  on cuDSS 1.0.

## fp64-lazy-symmetric: LDL^T

`fp64-lazy` with `symmetric=true`.

- **Does:** cuDSS factors the lower triangle as LDL^T instead of the whole matrix as LU. This package
  checks that the matrix is symmetric at each analysis and every 20th factorization.
- **Leaves unchanged:** the solution, on a symmetric matrix.
- **Pays:** can pay on a large model, where factorization dominates the run. On the public mitral
  examples it gained nothing.
- **Refuses:** a matrix that is not symmetric; the run ends. The input's `symmetric_stiffness` is not
  read for this: the matrix decides.
- **More:** [design](design/linear_solve.md#the-symmetric-type);
  [finding on three GPUs](../findings/2026-12-21_linear-presets-mitral-gpus.md);
  [earlier finding on cuDSS 0.8](../findings/2026-12-04_cudss-symmetric-type.md).

## fp32-refine1: FP32 factors, one refinement

`fp64-lazy` with `factor_dtype="float32"` and `refine=1`. Exploration only.

- **Does:** cuDSS factors an FP32 copy of the scaled matrix. Each solve takes one refinement step: an
  FP64 residual and a second back-solve on the same factors. A run is warned once where that step
  reduces the residual by less than ten times.
- **Leaves unchanged:** the matrix, the residual and the test, all in FP64.
- **Pays:** on GPUs with low FP64 throughput. On a GPU with high FP64 throughput `fp64-lazy` was
  faster.
- **Refuses:** gradients.
- **More:** [design](design/linear_solve.md#fp32-factors);
  [finding on the thresholds](../findings/2026-12-19_cudss-fp32-factors.md);
  [finding on three GPUs](../findings/2026-12-21_linear-presets-mitral-gpus.md).

## fp32-auto: refined to an error estimate

`fp32-refine1` with `refine="auto"`. Exploration only.

- **Does:** repeats the refinement until an estimate of the solution's error meets a tolerance. Where
  it stalls, the matrix is factored in FP64, and so is every later one of the run.
- **Leaves unchanged:** as `fp32-refine1`.
- **Pays:** it guards accuracy, not speed: each step is another back-solve.
- **Refuses:** gradients.
- **More:** [design](design/linear_solve.md#automatic-refinement);
  [finding on three GPUs](../findings/2026-12-21_linear-presets-mitral-gpus.md).

## fp32-stagnation-symmetric: refined until it stops improving

FP32 factors with `refine="stagnation"` and LDL^T. Exploration only.

- **Does:** refines each solve until its row-wise backward error is at its floor or stops improving. A
  solve whose first step stalls is redone on FP64 factors made for it alone, which costs an analysis
  and a factorization. A time step's retries use FP64 factors after its second failed attempt, or on
  its last retry; the next step is FP32 again. `stagnation_fp64_after` changes that count.
- **Leaves unchanged:** as `fp32-refine1`, and each solve meets the FP64 limit of the test.
- **Pays:** meant for large models with a symmetric stiffness, where the factorization saves the most.
  On the public mitral examples `fp32-refine1` was faster. This was slower than `fp64` on one of
  them on every GPU, and on all three on the GPU with high FP64 throughput.
- **Refuses:** gradients, several right-hand sides, and a matrix that is not symmetric.
- **More:** [design](design/linear_solve.md#refinement-to-stagnation);
  [finding on three GPUs](../findings/2026-12-21_linear-presets-mitral-gpus.md).

## fp32-refine0-gated: small blocks left out

`fp64-lazy` with FP32 factors, `refine=0`, `analysis_gate=0.1` and `pattern_pad="keep_last"`.
`fp32-refine0-gated-symmetric` adds LDL^T and its check. Exploration only.

- **Does:** keeps the analysis also where the blocks outside its pattern are small: their norm is at
  most 0.1 of the norm of all that contact added since the solver's first pattern. Those blocks are
  left out of the factored matrix. A new analysis also covers the matrix's own pattern at the
  analysis before, as zero blocks, so a contact pair that moves back finds its place. No refinement.
- **Leaves unchanged:** Newton's residual. The factored matrix is not the tangent, so the iterates
  differ. The backward error test is made against the factored matrix, and does not see the blocks
  left out. The first pattern is kept for the life of the process, so a gated run can depend on the
  gated runs before it there.
- **Pays:** for screening many forward runs where contact changes often. Check the end state against
  `fp64`. Its speed is not in a finding yet.
- **Refuses:** gradients and several right-hand sides.
- **More:** the rows `analysis_gate` and `pattern_pad` of the [solver options](solver_options.md#keys);
  row A34 of [beyond_febio.md](design/beyond_febio.md).

## constrained_rows and nd_nlevels, over a lazy preset

`--constrained-rows leave_out` and `--nd-nlevels N` beside a lazy preset. No preset names them.

- **Does:** a node constrained in all three components, prescribed or fixed, is an equation by itself:
  a 1 on the diagonal, zeros beside it, and its right-hand side as the solution. `leave_out` gives
  cuDSS the matrix without those rows, so the ordering and the factors are of fewer. `nd_nlevels` is
  the depth of cuDSS's nested dissection (its own is 10): another ordering of the same matrix.
- **Leaves unchanged:** the solution, the run and the gradient, to round-off. The rows left out are
  found from the matrix's values and checked at every load; a constraint released in the run brings a
  new analysis with its row in it.
- **Pays:** `leave_out` where many nodes are prescribed, as a rigid tool's surface moved into a model.
  The best depth depends on the matrix and the card: time 11 to 13 against the default.
- **More:** the rows `nd_nlevels` and `constrained_rows` of the [solver options](solver_options.md#keys).

## contact_pattern near, over a lazy preset

`--contact-pattern near` beside any preset but `fp64`, or beside `linear_solver="cudss-lazy"`. No preset
names it.

- **Does:** `"neighbours"` adds zero blocks around the points that press, so a point that comes into
  contact later can still cost an analysis. `"near"` adds them around every point within a mean facet
  edge of the surface, pressing or not. They are not stored in the matrix: cuDSS's pattern takes them
  in only when an analysis is made anyway.
- **Leaves unchanged:** the matrix, the run and the gradient, as `"neighbours"` does.
- **Pays:** where a slide or a release keeps bringing new points into contact. The wider pattern costs
  some fill in every factorization, and no time on an application is recorded yet, so time it against
  `fp64-lazy` on your model.
- **Limits:** edge-to-surface sliding contact only. With rigid bodies or eliminated constraints the
  interface uses `"neighbours"`, and the log says so. The closest-point form gives no blocks until one
  of its points presses. With a solver other than `"cudss-lazy"` the blocks are not used.
- **More:** the row `contact_pattern` of the [solver options](solver_options.md#keys);
  [design](design/linear_solve.md#lazy-analysis-and-the-neighbour-pattern).

## Other cuDSS methods

No preset names these. The FP32, refinement and symmetric options above apply to each.

- **`cudss`** is what `auto` means on a GPU. By name it is an error, not a slower solve, where cuDSS is
  missing.
- **`cudss-padded`** keeps the union of every pattern seen, with zeros where a matrix has no block, and
  analyses again only at a block never seen. Exact. The union never shrinks, so the factors grow with
  the history of the contact.
- **`cudss-reuse`** is `cudss-padded` that also keeps old factors: they precondition GMRES on the
  present tangent, which is factored only when GMRES needs too many iterations. Newton's direction is
  that of the present tangent, to GMRES's tolerance; GMRES's solution is tested as a whole, not row by
  row. It was not faster at the size measured
  ([finding](../findings/2026-11-29_newton-strategies-gpu.md)). `nonlinear="reuse"` always solves with it,
  and refuses a linear preset beside it unless `cudss-reuse` is given over the preset.

The design of both: [linear_solve.md](design/linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves).
## Pivoting

Every preset keeps cuDSS's own pivoting, `AUTO`. `--pivot NONE` or another type can factor faster, but
small or zero pivots can then lose accuracy, and the backward error test is the only guard.
Exploration only; gradients and several right-hand sides are refused
([table](design/linear_solve.md#pinned-cudss-settings)).
