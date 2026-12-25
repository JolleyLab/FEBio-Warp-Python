# Linear solve, nonlinear strategy and the GPU runs

How the tangent is solved: the methods behind one call, cuDSS on the device and the rules every
cuDSS solve follows, the linear presets, and FEBio's quasi-Newton strategies around them. It leans
on [run_path.md](run_path.md) (the Newton step) and [contact_in_run.md](contact_in_run.md) (the
contact matrix). The form and its rules are in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **One call, many methods**, as FEBio's `LinearSolver::Factor` and `BackSolve`: Warp's Krylov
  methods with a diagonal preconditioner, SciPy's sparse LU on the host, four cuDSS methods on the
  device, and solvers registered from outside. The default, `"auto"`, is cuDSS on a CUDA device
  where it is installed, else the sparse LU.
- **cuDSS carries the application runs.** On thin shells the Krylov methods need hundreds of
  iterations a solve; better preconditioners are not studied (L1, L2).
- **Every cuDSS solve follows one set of rules** (section 6): settings pinned, matching off, the
  matrix scaled, every solution tested row by row, a failed solver dropped.
- **Linear presets** name the linear solve as a whole and change no converged solution; FP32
  factors are for exploration only.
- **The input's strategy** (BFGS, Broyden, full or modified Newton) runs as FEBio runs it, with
  FEBio's line search.
- **Refused:** a dense solve, a method not installed, a cuDSS method on the CPU, JFNK.
- **Gradients:** the adjoint solves the transpose of the exact tangent with the run's method, and
  sees neither the strategy nor reused factors.

## 2. Choosing a method

```mermaid
flowchart TB
    K["Tangent, 3x3 blocks<br/>structural + contact"] --> m{"linear_solver"}
    m -- auto --> dev{"CUDA device and<br/>cuDSS installed ?"}
    dev -- yes --> cu["cudss"]
    dev -- no --> lu["direct: SciPy sparse LU<br/>on the host"]
    m -- by name --> named["cudss, cudss-lazy, cudss-padded,<br/>cudss-reuse, direct, sparse,<br/>cg, bicgstab, gmres, registered"]
    cu --> rules["Pinned settings, scaling,<br/>backward error test (section 6)"]
    named --> rules
    m -.-> pre["FSAI, block Jacobi<br/>not built"]:::todo

    classDef todo stroke-dasharray: 5 5
```

### Linear presets

`analysis/choices.py`: `LINEAR_PRESETS` (the keys), `LINEAR_PRESET_INFO` (status and use),
`LINEAR_PRESET_ALIASES` (old names, still accepted); A31 of [beyond_febio.md](beyond_febio.md). The
table of every preset is rendered from them in the [solver options](../solver_options.md#presets):
`fp64` and `fp64-lazy` for results to report, `fp64-lazy-symmetric` for the same on a symmetric
stiffness ("The symmetric type"), and the FP32 ones (`fp32-refine1`, `fp32-auto`,
`fp32-stagnation-symmetric`, `fp32-refine0-gated` and its `-symmetric` form) for exploration. `register_linear_preset` adds a package's own: a
built-in base with keys over it, under a name not starting with `fp32` or `fp64`.

Asked for by `--linear-preset NAME`, the run-file key `linear_preset`, or `expand(name)`. Without
one a run is "auto", its physics preset's pattern, FP64. A setting given by itself (`--linear-solver`,
`--contact-pattern`, `--factor-dtype`, `--refine`, `--pivot`, `--symmetric`, or the run file's keys) comes over the preset, and
the preset over the physics preset. Refused: a cuDSS preset without cuDSS or on the CPU, a preset
beside `nonlinear="reuse"`, FP32 factors without cuDSS, a `pivot` other than AUTO without cuDSS,
`symmetric` without cuDSS; a run file that asks for one is refused when it is read
(`tests/test_linear_presets.py`, `tests/test_cudss_run_options.py`, `tests/test_runfile.py`). Every run
logs one line:

    linear preset: fp64-lazy → linear_solver "cudss-lazy", contact_pattern "neighbours", FP64 factors, refine 0 (overrides: none)

"neighbours" gives the run and the adjoint gradient of "pairs" (`tests/test_contact_pattern.py`,
Gradients).

### Pinned cuDSS settings

Set before every analysis (`cudss.pin_settings`, from `SETTINGS`, `MATCHING`, `PIVOT`, `PIVOT_EPSILON_FP32`)
and read back by `tests/test_cudss_settings.py`; why, in section 6, "Every cuDSS setting is pinned".

| cuDSS parameter | Set | cuDSS 1.0.0 default | Why |
| --- | --- | --- | --- |
| `MATCHING_ALG` | `NONE` | `AUTO` | The scaling does what its scaling did; the analysis then depends on the pattern alone |
| `PIVOT_TYPE` | `AUTO`; another with a run's `pivot` (`run(pivot="NONE")`, the run-file key `pivot`, `--pivot NONE`; every preset `AUTO`) or `cudss.PIVOT` | `AUTO` | Exploration only, with FP64 or FP32 factors and any refinement: no pivoting can factor faster, and the backward error test guards each solve, at the FP32 thresholds with FP32 factors; the log says "exploration only". `back_solve_many` on such factors, and every gradient entry while one is in force or on a solver made with one, are refused (`CudssNumericalError`) until a gradient check passes without pivoting |
| `PIVOT_EPSILON` | 1e-13 (FP64 factors), 1e-5 (FP32) | -1, resolved to those | cuDSS's value per precision, fixed; absolute, so the scaling makes it mean the same on every model |
| `IR_N_STEPS` | 0 | 0 | The backward error test refines |
| `DETERMINISTIC_MODE` | 0; 1 with `cudss.DETERMINISTIC` | 0 | "Repeatability from run to run" |
| `REORDERING_ALG`, `HOST_NTHREADS` | `DEFAULT`, not set; `cudss_reuse.REORDERING`, `HOST_THREADS` change them | the same | |
| The rest of `SETTINGS` (pivoting, superpanels, hybrid modes, memory, downcasting, algorithms) | cuDSS 1.0.0's defaults | | So that a new release changes no solve unseen |

Parameters not set are held at their read-back values (`cudss.READ_BACK`). With the matching off
the analyses of the valve runs take about half the time and the runs 19 to 23 % less, every count
unchanged ([record](../../findings/2026-12-19_cudss-matching-off.md)).

## 3. The problems to solve

| | Mitral closure (`P2Prolapse_Mitral`, `Parametric_Mitral`) | Device deployment (model repository project 152 baseline) |
| --- | --- | --- |
| Unknowns | Up to 44,646 (two 3-vectors per shell node) | Larger: solids, a frame and its tools |
| `symmetric_stiffness` | symmetric | non-symmetric |
| Quasi-Newton | BFGS, `max_ups` 10 | Broyden, `max_ups` 0: a reformation every iteration |
| Line search; `max_refs` | `lstol` 0.9, `lsiter` 5; 15 | `lstol` 0.9; 50 |
| Hard because | Thin shells, self-contact, `tangent_scale` 10 | A stiff device against a soft vessel; contact |

FEBio solves both with a sparse direct solver.

## 4. What Warp and cuDSS provide

From Warp 1.20.1's `warp.optim.linear`: `cg`, `cr`, `bicgstab`, `gmres`; `preconditioner(A, "diag")`,
scalar Jacobi, which the Krylov methods here use; three block-Jacobi variants, not tried; `FSAI`, a
factorized sparse approximate inverse of a symmetric positive definite matrix that refits values on
a fixed support, run once on a plate and not studied; no sparse factorization. A direct solve suited a thin plate
and Krylov methods a large compact solid
([record](../../findings/2026-11-27_cg-against-cudss.md)).

### A direct solver on the device: cuDSS

NVIDIA's sparse direct solver for the GPU, reached through nvmath-python 1.1.0 and CuPy at the
versions the `gpu` extra pins (`gpu-cu12` for CUDA 12; [compatibility](../compatibility.md)).

| Point | cuDSS | Here |
| --- | --- | --- |
| Refactorization | The cuDSS team: essentially a factorization's work, but for the `COLAMD` reorderings | Nothing lost with the default reordering |
| A changing pattern | The cuDSS team: a new analysis, since one new nonzero can change the fill globally; they recommend a superset pattern with explicit zeros where blocks are likely | "cudss-padded" and the "neighbours" pattern (section 6) |
| Transpose solve | `CUDSS_CONFIG_SOLVE_MODE` solves A^T x = b on A's factors; not an argument of nvmath-python's `DirectSolver`. The cuDSS team confirms that setting it through the bindings is correct on the pinned versions, except with a Schur complement or `COLAMD`. The Warp team pointed us to it as the mode commonly used for automatic differentiation | Built on a branch: the same gradients, no gain, not merged ([record](../../findings/2026-12-20_cudss-transpose-adjoint.md)); L5 |
| Several right-hand sides | The cuDSS team pointed out that the solve phase takes a dense right-hand side of any number of columns on the factors at hand | Section 5 |
| Deterministic mode | Set before the analysis; one right-hand side at a time, as the cuDSS team confirms for this route | `cudss.DETERMINISTIC` |
| Types | `SPD` returned NaN on an indefinite matrix without raising | `GENERAL`; `SYMMETRIC` an option |

## 5. The interface

`solvers/linear/warp_linear.py`. FEBio's `LinearSolver` (NumCore, `e4df3f8`) has `PreProcess`,
`Factor` and `BackSolve`; here `factor(A, method)` returns a `Factors` with `back_solve(b)` and
`back_solve_many(B)`, and `solve(A, b, method)` does both.

| Method | `factor` | `back_solve` |
| --- | --- | --- |
| `"direct"`, `"sparse"` | SciPy's SuperLU on the host, ordered by minimum degree of A + A^T | On the host |
| `"cudss"` | Analysis where the pattern is new, then factorization (`CudssSolver`) | cuDSS's solve phase |
| `"cudss-padded"`, `"cudss-reuse"`, `"cudss-lazy"` | On the grown or lazy pattern (`cudss_reuse.py`); reuse of older factors belongs to `solve` | The same |
| `"cg"`, `"bicgstab"`, `"gmres"` | Matrix and diagonal preconditioner kept | A Krylov solve, as FEBio's iterative solvers in `BackSolve` |

- **"auto"** (`resolve`): `"cudss"` on a CUDA device with cuDSS, else `"direct"`, with a
  `SlowSolverWarning` on a CUDA device. A named method is never replaced.
- **No dense solve.** Without SciPy `"direct"` and `"sparse"` raise `SolverUnavailable`, an
  `ImportError` the time stepper does not retry; `run` asks `check_linear_solver` before solving, and
  `check_available(method)` answers before a model is built (`tests/test_linear_solvers.py`). A solve
  that fails numerically is a failed step.
- **Symmetry.** Every method a run uses factors the general matrix (L3).
- **Gradient.** The adjoint solves `bsr_transposed(A)` of the exact tangent with the run's method
  (`sensitivity/adjoint.py`); the solvers are not on a tape.

### Several right-hand sides in one call

`back_solve_many(B)` takes one right-hand side per row of a `vec3d` device array, for the forward
sensitivities ([sensitivity.md](sensitivity.md), section 11); FEBio's `BackSolve` takes one vector.
SuperLU solves a matrix right-hand side; the cuDSS methods solve k columns in one solve phase on the
factors that serve `back_solve` (`cudss.solve_columns`; `factor(..., columns=c)` bounds a call),
column by column in the deterministic mode; the Krylov methods solve row by row. nvmath-python fixes
the right-hand side's shape when a solver is made, so `_cudss_backend.py`, the only module that
reads its private attributes, calls the solve phase through the bindings (`tests/test_cudss_reuse.py`).

### A solver of one's own

`warp_linear.register(name, factory)` adds a method, as FEBio registers a `LinearSolver`
(`REGISTER_FECORE_CLASS`, `FELINEARSOLVER_ID`, NumCore.cpp). `factory(A, columns)` returns a
`Factors`; the name is then taken by `factor`, `solve`, `run` and the gradients, never by "auto",
and refused by `nonlinear="reuse"`. A run's `factor_dtype` and `refine` do not reach it: it may
declare its own (`registered_precision`), and drop its solvers that fell back to FP64 in
`drop_fallen_back()`, called at every run's start (`tests/test_linear_solvers.py`, Register;
`tests/test_linear_presets.py`, Registered).

## 6. Current settings and rules

### cuDSS on the device

`solvers/linear/cudss.py`. The BSR pattern becomes scalar CSR index arrays and a gather map once on
the device; each factorization gathers the values; the analysis is kept while the pattern stays;
CuPy views Warp's arrays without a copy. A solver is kept per device, size and setting
(`cudss.settings_key()`); a new one drops those of its size under other settings
(`evict_other_settings`). A solver whose
analysis, factorization or solve fails is dropped (`cudss.discard`); a failed time step keeps the
others, since with the matching off an analysis on a singular matrix serves its pattern's regular
ones (R11 of [restart.md](restart.md), section 13; `tests/test_cudss_failure.py`).
`warp_linear.drop_cudss_solvers` drops one size, for a reference that starts its solver anew.

### A pattern that only grows, and factors reused across solves

`solvers/linear/cudss_reuse.py` (`tests/test_cudss_reuse.py`). FEBio keeps one matrix profile,
rebuilt when contact changes, and solves with old factors between reformations.

| Method | What it does |
| --- | --- |
| `"cudss-padded"` | Keeps the union of every block pattern given; a matrix inside it is only factored; a new block analyses again. The union never shrinks |
| `"cudss-reuse"` | The same; an earlier matrix's factors precondition GMRES with the current one to 1e-10 (`RTOL`). Above 12 iterations (`MAX_INNER`), or after a solve above 6 (`STALE`), the current matrix is factored. Newton's direction is the exact tangent's |
| `"cudss-lazy"` | Below |

Adding a new block's structural neighbours to the union (`PAD_NEIGHBOURS`) is off: on HLHS it made
the union 2.5 times larger and the run slower. The contact matrix is
built for the pairs in hand, and the smooth form's pair list holds the pairs within `R_out` plus a
margin of 0.2 `R_out` (`contact/in_run.py`, `SMOOTH_SKIN`), kept while no point has moved half the
margin (a neighbour list with a margin: Verlet, Phys Rev 1967;159:98-103); its extra pairs are zero
blocks that keep the pattern. FEBio's form takes it as an option (`FEBIO_SKIN`, 0 by default;
[contact_in_run.md](contact_in_run.md)).

### Lazy analysis and the neighbour pattern

Options that change nothing solved, only how often cuDSS analyses.

- **`"cudss-lazy"`** (`LazyCudssSolver`) keeps the analysis while the blocks outside its pattern are
  zero, as for pairs listed but not pressing: exact. A nonzero block outside forces an analysis on
  the matrix's own pattern, so the factors do not grow with the contact's history.
- **`contact_pattern="neighbours"`** (`contact/pattern.py`; both forms of edge-to-surface sliding).
  A pressing point also carries zero blocks over the nodes of the facets around its facet, so a slide
  to the next facet stays inside; those of points more than a mean facet edge clear are left out, but
  for a nonzero block, with a warning. With another solver the zeros only add fill.
- **`contact_pattern="near"`** does this for every point that is not far, pressing or not, and only at
  a new analysis; the limits are in `contact/pattern.py`.

Valve closures with smooth contact ran in 0.76 to 0.87 of the time of `"cudss"`, and the project 152
baseline with `"neighbours"` too in 0.43, with 99 analyses for 1,088, counts and end state unchanged
([record](../../findings/2026-12-07_cudss-lazy-neighbours.md)). A Woodbury correction for the blocks
outside is shelved
([record](../../findings/2026-12-20_woodbury-out-of-pattern.md)).

### CuPy's pool and a pattern that changes size

cuDSS allocates by plain `cudaMalloc` while CuPy's pool keeps every block freed (the cuDSS team's
reading), and a pattern of a new size cannot reuse them: on the project 152 baseline the pool filled
a 16 GB card. So a replaced solver frees its analysis and arrays and empties its device's CuPy pool
(`CudssSolver.close`; the padded solvers before each analysis), for a few percent of a reformation.
Test:
`test_a_new_pattern_frees_the_old_analysis` in `tests/test_cudss_reuse.py`.

### Every direct back-solve is tested

A solution x of M x = b, M the matrix factored, is used only if every row passes Oettli and Prager's
componentwise backward error test, |M x - b|_i <= 1e-6 (|M| |x| + |b|)_i (`cudss.check`,
`ROWWISE_TOL`), plus 2.2e-308 for underflow in a model at rest with no load (`UNDERFLOW`);
non-finite fails. A finite solution with a row above 1e-9 (`NEAR_TOL`) is refined once on the same
factors and tested again; still failing, it raises `CudssNumericalError`, the solver is dropped and
Newton cuts the step. One step of refinement makes LU row-wise stable (Skeel, Math. Comp. 35, 1980).
FEBio's Pardiso refines once (`m_iparm[7] = 1`, NumCore/PardisoSolver.cpp) and refuses nothing (A27
of [beyond_febio.md](beyond_febio.md)). By rows, because with the matching off a matrix with a zero
row comes back finite with a healthy normwise error. The test covers `back_solve`,
`back_solve_many`, `solve_columns` (sensitivities, adjoint) and each substitution inside
"cudss-reuse"'s GMRES, whose solution is held normwise against the current matrix
(`KRYLOV_NORMWISE_TOL`, 1e-7); a failure there refactors. Perturbed pivots are counted and warned of
(`CudssPivotWarning`), not refused. Tests: `tests/test_cudss_guard.py`.

### Every factored matrix is scaled first

Both modules factor S M S, S = diag(s) (`cudss.scale_held`): four sweeps (`SCALE_SWEEPS`) of a
symmetric max-norm equilibration (Ruiz, RAL-TR-2001-034, 2001), each scaling row and column i by
1 / sqrt of the row's largest entry (1 for a zero or non-finite row), before each analysis and
factorization. A back-solve returns s y of (S M S) y = s b; the backward error measure is invariant
under it. Why: with the matching off cuDSS perturbs pivots below an absolute threshold, so a regular
matrix with small rows was solved wrong; scaled, it solves to round-off from 1e-24 to 1e12. A row of
round-off is scaled and solved like any other, with no floor: no threshold tells it from a row small
by its units, and such a case is loud (|x| near 1e12) and refused by the slack-truss check
(`tests/test_truss_gradient_table.py`). FEBio leaves scaling to Pardiso (A28). Tests:
`tests/test_cudss_scaling.py`.

### Every cuDSS setting is pinned

The values of section 2 are cuDSS 1.0.0's defaults read back through nvmath-python 1.1.0, except
the matching, so a solve does not depend on the release installed. The matching's
permutation is computed from the values the analysis sees, so with it on a solve depended on the
matrix analysed; the cuDSS team confirms that a reused analysis keeps the matching of its values,
and that a user permutation turns it off. It protects a structurally zero diagonal, from true
Lagrange multipliers, which this package does not build (`laugon` LAGMULT is refused);
`cudss.MATCHING = "AUTO"` restores it. `tests/test_cudss_settings.py` reads each method's whole
configuration back against `cudss.expected_config`, so a release that changes a default fails
there.

### Rules for every cuDSS solver

For this package and any built on it (`cudss.FactorOptions`, the base of both solver classes):

1. A solver is made only by `cudss.make_solver`, which builds the type and pins every setting; a
   test checks the source for other calls of nvmath-python's constructor.
2. The matrix is scaled in FP64 before each analysis and factorization and copied to the factors'
   precision; perturbed pivots are counted; every direct back-solve is refined as `refine` says and
   tested with its precision's thresholds (`guard_thresholds`).
3. A failed solver is discarded from its registry, which keys on `cudss.settings_key()`.
4. Each solver class has the read-back test (`cudss.assert_pinned`) and the checks of
   `tests/test_cudss_guard.py`, `test_cudss_scaling.py` and `test_cudss_failure.py`.
5. At every move of the Warp, cuDSS, nvmath-python or CuPy pin and every change to this sequence:
   the read-back test, and the applications timed alone, with analysis seconds and counts, against
   the previous pin or commit ([testing.md](testing.md), section 8).
6. A stand-alone probe of cuDSS may build a solver directly; it states its settings, and its numbers
   are not quoted as a solver's.

### FP32 factors

For exploration: `run(factor_dtype="float32", refine=1)`, the run-file keys, `--factor-dtype`,
`--refine`, with any cuDSS method (A29 of [beyond_febio.md](beyond_febio.md)). A float32 copy of the
matrix scaled in FP64 is factored; the refinement's residual and the backward error test are in FP64. One refinement is the default (`cudss.default_refine`). A solution is refused above 1e-4
after it (`FP32_ROWWISE_TOL`) or 1e-3 without (`FP32_ROWWISE_TOL_UNREFINED`).

The test does not bound the forward error: on the thin shell of `tests/test_cudss_precision.py`
(Contraction), of condition about 1e8, the FP32 solve with one refinement passed and was 20 % from
the FP64 one. The refinement's contraction, \|r1\|_inf / \|r0\|_inf, about cond(M) times the
factors' unit round-off (Higham, section 12.1), shows it: above 0.1 (`CONTRACTION_TOL`) a Newton
solve is kept with a warning once (`CudssRefinementWarning`), since Newton's FP64 residual holds the
run, and several right-hand sides are refused. A gradient has no Newton iteration after it, so every
gradient entry refuses FP32 factors, with any refinement. A result to report is made with FP64. FP32 with one
refinement was 3 to 11 % faster than FP64 on the four applications, with the same counts
([record](../../findings/2026-12-19_cudss-fp32-factors.md)). cuDSS's own downcasting stores factors
in FP32 after an FP64 factorization, saving memory but not time; it is pinned off.

### Automatic refinement

`refine="auto"`, FP32 factors only, by name (`fp32-auto`, `--refine auto`). Each step's
correction is measured against the solution, delta_k = \|dx_k\|_inf / \|x_k\|_inf; the step ratio is
delta_k / delta_(k-1), delta_0 = 1; the forward error is estimated as delta_k q / (1 - q), q the
largest ratio seen (`cudss._refine_auto`). It stops when the estimate is within 1e-6 (`AUTO_TOL`)
after at least two steps (`AUTO_MIN_STEPS`, so a slow part of the error is seen), or at a correction
below 1e-12 of the solution. It stalls at a ratio above 0.1, a correction not finite, or 6 steps
(`AUTO_MAX_STEPS`): the solver then factors the same scaled matrix in FP64 through `make_solver`,
and every cuDSS solve of the run after it is FP64, with a `CudssFallbackWarning`. A solver
that fell back is dropped at the next run's start. "auto" is for safety, not speed:
it was not faster than FP64 on the applications (same record). Tests:
`tests/test_cudss_refine_auto.py`, `tests/test_cudss_run_options.py`.

### Refinement to stagnation

`refine="stagnation"`, FP32 factors and cuDSS only (`fp32-stagnation-symmetric`, with
LDL^T; `--refine stagnation`); exploration only (A33). Each back-solve is refined in FP64 while its
residual is above FP64 round-off or its row-wise backward error above `NEAR_TOL`, and while each step
halves one of them, up to `STAGNATION_MAX_STEPS` (`cudss.refine_to_stagnation`). A first step that
contracts the residual by less than `STAGNATION_STALL` stalls: that solve is redone on FP64 factors
made for it and freed. Each solve is tested at FP64's thresholds. Where "auto" moves the rest of
the run to FP64 after a stall, this value moves only a time step's retries, after its second failed
attempt (`STAGNATION_FP64_AFTER`) or on its last retry, one FP64 solver per pattern, FP32 again once
it converges. It pays on large models of a symmetric stiffness. Gradients and several right-hand
sides are refused. Counters `STATS["stagnation_*"]`; `tests/test_cudss_refine_stagnation.py`.

### The symmetric type

`symmetric=True` of the three solver classes, and a run's `symmetric` (`run(symmetric=True)`, the
run-file key, `--symmetric`; False by default and in every preset but those named `-symmetric`; cuDSS methods only): cuDSS's
SYMMETRIC type with the LOWER view (LDL^T), for a model whose stiffness is symmetric. Only the lower
triangle is factored, so \|M - M^T\|_F / \|M\|_F is checked at each analysis, every
20th factorization and before several right-hand sides, and refused above 1e-10 (`SYMMETRY_TOL`)
with a ValueError that ends the run, where FEBio mirrors the lower triangle (A30). The input's
`symmetric_stiffness` is not read for it: each term reads its own, so the matrix check decides. The
type is in `settings_key`; a gradient after the run is GENERAL. A symmetric model gains most with
FP32 factors and refinement beside it.

### FEBio's quasi-Newton strategy

`solvers/nonlinear/newton.py`: a `Strategy` beside `solve_step`, which keeps the line search, the
convergence check and the contact step rule; one per analysis step, as in FEBio.

| `nonlinear` | Strategy |
| --- | --- |
| `"input"` (default) | The input's `qn_method` as FEBio runs it: `BFGS`, `Broyden`, `ModifiedNewton`, `FullNewton`; JFNK is refused |
| `"newton"` | `FullNewton`: reformed every iteration, whatever the input asks |
| `"reuse"` | `FullNewton` with `"cudss-reuse"` |

`material_tangent` is a separate choice: `"febio"` (default) adds a material's `tangent_scale`
([materials.md](materials.md), T14), `"exact"` does not. FEBio's path is both defaults with
`**FEBIO`.

FEBio's loop, by our reading of `FESolidSolver2::Quasin`, `FENewtonSolver::QNInit`, `QNUpdate`,
`ReformStiffness`, `BFGSSolver`, `FEBroydenStrategy` and `FELineSearch::DoLineSearch` at `e4df3f8`,
and built so:

- A step reforms if `reform_each_time_step` is set, `max_ups` is 0, or one is forced. Only a
  reformation zeroes the update count, so kept factors carry their updates into the next step.
- After an unconverged iteration, a line search step below `lsmin`, or an energy norm above its
  largest with `diverge_reform` (which also restarts the reference norms), forces a reformation and
  holds back convergence. Otherwise an update, refused with a reformation at `max_ups` 0, at
  `max_ups` - 1 updates, or when c = sqrt(\|D.G / D.H\|) exceeds `cmax`.
- BFGS stores v = -c H - G and w = D / (D.G), D the step, G = R0 - R1, H = s R0; FEBio's
  positive-definiteness test is commented out. Broyden updates the inverse, H + (d - H G) d^T H /
  (d^T H G), stores R = q - du, D = -s du, rho = 1 / (D.R), and reads `cmax` without using it.
- A reformation counts toward `max_refs`; one more fails the step. A step's first right-hand side
  includes K times the prescribed increment of the last reformation (`m_Fd`).

Inner products stay on the device (`wp.utils.array_inner(..., out=)`); only the two that decide on
`cmax` are read. `FullNewton` lacks the rules on `lsmin` and a growing energy norm. The contact step
rule (`R_out` per iterate, [contact_in_run.md](contact_in_run.md)) is this code's.
With `"input"` the suite problems FEBio ran with BFGS, and small inputs set so that each rule acts,
take FEBio's counts on CPU (`tests/test_febio_suite.py`, `tests/test_quasi_newton.py`); `di03` and
`mi31` are sensitive to round-off in FEBio too, whose builds take 213 to 252 iterations on `di03`. With BFGS forward the gradients are those of full
Newton to 1e-6 (`tests/test_sensitivity_over_steps.py`).

### Strategies measured on a GPU

On the mitral closure the input's BFGS with the exact tangent was fastest and FEBio's path, with
`tangent_scale` 10, slowest: the scaled tangent costs about ten iterations a step and the stepper
takes smaller steps. Reused factors were not faster at 45,000 unknowns
([record](../../findings/2026-11-29_newton-strategies-gpu.md)). So a model of our own sets
`tangent_scale` to 1, and the `febio_warp` preset uses the exact tangent.

### Repeatability from run to run

Sums by many threads round in an order that varies on CUDA, so two runs can differ in the last
digits, and a decision at a threshold can fall the other way. Nothing here is verified bitwise.
Two switches, off by default: Warp's deterministic mode (`wp.config.deterministic =
wp.DeterministicMode.RUN_TO_RUN`, `deterministic_max_records = 8`, before the kernels compile;
`FEBIO_WARP_TEST_DETERMINISTIC=1` in `tests/support.py`) for atomic sums, and `cudss.DETERMINISTIC`.
The inner products, the structural matrix (a gather through `BsrTripletMap`) and the host solvers
are not sources. On suite `sh58`, 400 runs on CUDA took 429 to 447 iterations against FEBio's 435,
the norm up to 1.2e-4 from FEBio's, as the steps at which `dtol` is met fall either way; Warp's mode
gave 435 every time. The test's CUDA allowance comes from this (`tests/test_febio_suite.py`; row 7a
of [deviations.md](deviations.md)). Both switches cost a third to a half more time on the closure.

Every kernel compiles in Warp's mode, which refuses an array that both takes atomic sums and is read
or written directly, and refuses a backward pass whose atomic sums it cannot bound, so the pair
enumeration of `contact/search.py` runs off the tape. Such kernels write each slot once from local sums, or form terms in one kernel
and add them in the next (`tests/test_deterministic_kernels.py`, which also compares two runs bit for
bit).

### Standing measurements

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| Matching off | Analyses about half the time; runs 19 to 23 % less | Three valve closures | Quadro RTX 8000 | cuDSS 1.0.0, nvmath-python 1.1.0 | `c049ec9` | [record](../../findings/2026-12-19_cudss-matching-off.md) |
| `fp64-lazy` | 0.76 to 0.87 of `"cudss"`; 0.43, and 99 of 1,088 analyses | Two valve closures; project 152 baseline | Tesla P100 | cuDSS 0.8.0.10 | not recorded | [record](../../findings/2026-12-07_cudss-lazy-neighbours.md) |
| FP32 factors, 1 refinement | 3 to 11 % faster, the same counts | Four applications | Quadro RTX 8000 | cuDSS 1.0.0 | `5412e91` | [record](../../findings/2026-12-19_cudss-fp32-factors.md) |
| Pair-list margin 0.2 `R_out` | The closure 77 s against 118 s without | `P2Prolapse_Mitral`, smooth form | Quadro RTX 8000 | Warp 1.19.0, cuDSS 0.8.0 | `386b929` | [record](../../findings/2026-11-28_contact-pair-list-margin.md) |
| Several right-hand sides | 0.9, 2.3, 10.6 and 68 ms for 1, 16, 144 and 1,024 columns | A shell-like matrix, 30,000 unknowns | Quadro RTX 8000 | cuDSS 0.8.0.10, nvmath-python 1.0.1 | not recorded | |
| Strategy and tangent | `"input"`, `"exact"` 52 s; `"newton"` 75 s; FEBio's path 93 s | `P2Prolapse_Mitral` to 0.02 | Quadro RTX 8000 | Warp 1.19.0, cuDSS 0.8.0.10 | `c58038c` | [record](../../findings/2026-11-29_newton-strategies-gpu.md) |

## 7. Decision points

| ID | Decision | Options | Decided | Decides |
| --- | --- | --- | --- | --- |
| L1 | Order of work | (a) `FSAI` and block Jacobi first. (b) A direct solver first | cuDSS first; preconditioners not studied. Open | MJ, then Warp team |
| L2 | Iterative or direct at application size | (a) Preconditioned Krylov. (b) A factorization on the device (cuDSS, or Newton's Kamino routines). (c) A host direct solver | (b) cuDSS on a GPU and (c) on the CPU, through "auto"; (a) not measured at that size. Open | Warp team |
| L3 | Symmetry | (a) Follow `symmetric_stiffness`. (b) Always general | (b) by default; LDL^T a run's choice (`symmetric`). For Newton as for the adjoint, whose matrix is not symmetric; the symmetric type ran 4 to 8 % faster on two valves and was not adopted ([record](../../findings/2026-12-04_cudss-symmetric-type.md)) | Steve |
| L4 | Indefinite tangents | (a) Mass and damping. (b) Methods that need no positive definite matrix. (c) A tension-only chord (C1) | The direct solves take an indefinite matrix; for iterative ones, measurement 5. Open | Steve, Warp team |
| L5 | The adjoint solve | The transposed exact tangent factored; or cuDSS's transpose solve on Newton's factors | The first; the second gave no gain ([record](../../findings/2026-12-20_cudss-transpose-adjoint.md)) | Warp team |
| L6 | Quasi-Newton | (a) BFGS and Broyden as FEBio. (b) Full Newton | (a): `nonlinear="input"` and `material_tangent="febio"` are the defaults, on Steve Maas's proposal (issue 70); `"newton"`, `"reuse"` and `"exact"` stay as values | Steve, MJ |

## 8. Measurements to make

For the iterative methods; all open.

| # | Question | Case and measure |
| --- | --- | --- |
| 1 | Does `FSAI` or block Jacobi change the iteration count on thin shells? | Suite `sh11`: iterations and time per solve against `diag` and the direct solve |
| 2 | How much does dynamics help? | The same, dynamic at dt 1e-4 (on a shell patch the mass term did not lower CG's count) |
| 3 | Does it hold on the GPU? | The same two cases: time per iteration in update, assembly, solve |
| 4 | What does contact do to it? | `sh_self_contact_fold`, with and without contact blocks in the preconditioner |
| 5 | What do slack trusses do to it? | A quad4 patch with a truss network: does CG with `FSAI` converge; the smallest eigenvalue |
| 6 | What does the adjoint solve cost? | The run path's pressure gradient case: transpose against forward iterations |

## 9. Reserved

- Algebraic multigrid. Warp has none; an external library would be a new dependency.
- Arc-length control (`arc_length` is 0 in both inputs).
- Partial assembly; see [assembly.md](assembly.md) for what would reopen it.

## 10. Depends on

3x3 blocks and the fixed structural pattern ([run_path.md](run_path.md), section 4), and the contact
matrix of [contact_in_run.md](contact_in_run.md).
