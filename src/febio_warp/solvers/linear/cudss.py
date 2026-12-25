"""A sparse direct solve on the device with NVIDIA cuDSS. Optional.

Design note: docs/design/linear_solve.md.

FEBio counterpart: a direct LinearSolver (Pardiso, skyline), with its
three calls PreProcess (analysis of the pattern), Factor and BackSolve.

Why it is here. Warp 1.19 has no sparse direct solver, and its Krylov solvers
with the diagonal preconditioner need hundreds of iterations per solve on
shells (about 565 on an 1863-shell patch). cuDSS factors such a system in a
fraction of a second. It is reached through nvmath-python and CuPy, which
the "gpu" extra of this package installs, at the versions this module was
written against:

    pip install "febio_warp[gpu]"        (or: uv sync --extra gpu)

"gpu" has the CUDA 13 libraries and "gpu-cu12" the CUDA 12 ones, for an
older driver or card (docs/compatibility.md); nothing in this module depends
on which (tests/test_cudss_reuse.py and the valve closure pass with either).

Where they are installed, "auto", the default linear solver of a run, is
this method on a CUDA device (warp_linear.resolve).

How it fits the run path. The tangent is a warp.sparse BSR matrix with 3x3
blocks and a fixed pattern. cuDSS takes scalar CSR. The pattern is converted
once per matrix, on the device, into CSR index arrays and a gather map; each
later solve gathers the new values through the map, factors and solves. The
analysis (reordering and symbolic factorization) is done once and reused for
as long as the pattern stays, which is the life of the System. Nothing
leaves the device: the Warp arrays are viewed by CuPy without a copy.

The matrix type is GENERAL: the tangent can be non-symmetric (follower
pressure) and indefinite (slack or compressed chords), and with the SPD type
cuDSS returns NaN on an indefinite matrix without raising. The symmetric
indefinite type (LDL^T, SYMMETRIC with the LOWER view) is an option of the
solver classes (`symmetric=True`), for matrices that are symmetric (a
model with a symmetric stiffness); the class checks that they are. A run
asks for it with `symmetric` (`run(symmetric=True)`, the run-file key, or
`--symmetric`), which holds for that run only (`symmetric_in_force`);
GENERAL is the default (decision L3).

The factors are FP64 by default. FP32 factors (FACTOR_DTYPE "float32") are
a choice of a run, for exploration: the matrix is scaled in FP64 and a
float32 copy is factored, while the residual, the backward error test and
the refinement (REFINE) stay in FP64 (docs/design/linear_solve.md, "Rules
for every cuDSS solver").

Every cuDSS solver of this package, and of a package built on it, is made
by `make_solver`, the one call of nvmath-python's constructor, which pins
every setting (`pin_settings`); `assert_pinned` reads them back.

Not here yet: the transpose solve for the adjoint from the same factors,
and any use of the hybrid-memory or multi-GPU modes. cuDSS 1.0 has the
transpose solve (CUDSS_CONFIG_SOLVE_MODE); nvmath-python 1.1.0 has no option
for it, and it is reachable through the bindings' configuration as the other
settings here are (_cudss_backend.set_config), which the cuDSS team confirms
is a correct route on the pinned versions.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import time
import warnings
from typing import NamedTuple

import warp as wp

from . import _cudss_backend

#: cuDSS's deterministic mode (CUDSS_CONFIG_DETERMINISTIC_MODE, cuDSS 0.7.0
#: and later) for solvers made from here on, in this module and in
#: cudss_reuse.py. Off, cuDSS's default: a factorization and solve of the
#: same matrix can then differ in the last digits from one call to the next.
#: nvmath-python (1.1.0) has no option for it; it is set through its bindings
#: (_cudss_backend.py). The cuDSS documentation says the mode is set before
#: the analysis and supports one right-hand side only
#: (https://docs.nvidia.com/cuda/cudss/), so with it on `back_solve_many`
#: solves one column at a time, and says so once (until `reset`).
DETERMINISTIC = False

#: cuDSS's matching for solvers made from here on, in this module and in
#: cudss_reuse.py: a name of nvmath.bindings.cudss.MatchingAlg. "NONE", the
#: default here: the scaling of `scale_held` does what the matching's
#: scaling did for pivots, and the matching's permutation is computed from
#: the values at each analysis, so with it on a solve depended on the values
#: the analysis saw (docs/design/linear_solve.md, "Pinned cuDSS settings").
#: "AUTO" is cuDSS 1.0's own default. With it, a failed time step attempt keeps its solvers all
#: the same (`solve_step`): an analysis made on a singular matrix then makes
#: the next regular solve fail its backward error test, which drops the
#: solver, at the cost of one more failed attempt
#: (tests/test_cudss_failure.py, OneAnalysis).
MATCHING = "NONE"

#: cuDSS's pivoting for solvers made from here on, in this module and in
#: cudss_reuse.py: a name of nvmath.bindings.cudss.PivotType without its
#: "PIVOT_" prefix. "AUTO", the default and cuDSS 1.0's own. "NONE" factors
#: without pivoting, which can be faster. It is for exploration: without
#: pivoting a matrix with small or zero pivots (an indefinite one, or one
#: with zero diagonal entries) can lose accuracy, and the backward error test
#: is then the only guard (a failure drops the solver and fails the attempt,
#: as with AUTO). A choice of a run as well (`run(pivot=...)`, `pivot` of a
#: run file, `--pivot`), which holds for that run only (`pivot_in_force`).
#: Several right-hand sides on factors without AUTO pivoting are refused
#: (`refuse_many_without_pivoting`), and so is a gradient
#: (`refuse_gradient_without_pivoting`). With FP32 factors, for every
#: refinement, it is exploration only as well: every solve is then held by
#: the backward error test at the FP32 thresholds (`guard_thresholds`), and
#: the log says "exploration only" (`pivot_label`). Set before the analysis
#: (`pin_settings`, PIVOT_TYPE) and part of `settings_key`.
PIVOT = "AUTO"

#: The names PIVOT and a run's `pivot` take: cuDSS 1.0's PivotType without
#: its "PIVOT_" prefix, in its order (tests/test_cudss_settings.py reads
#: them back from the bindings). Here so a pivoting is checked without a GPU
#: package (`check_pivot`).
PIVOTS = ("AUTO", "NONE", "GLOBAL_COL", "GLOBAL_ROW", "DIAGONAL", "LOCAL_BLOCK", "BUNCH_KAUFMAN")

#: Every cuDSS setting of a solver of this package, set before its analysis
#: (`pin_settings`), so that a solve does not depend on the defaults of the
#: cuDSS or nvmath-python release installed. The values are cuDSS 1.0.0's
#: defaults as read back from a factored solver (nvmath-python 1.1.0), but for
#: the matching (MATCHING). The pivot
#: epsilon reads -1 (cuDSS's default) until the factorization resolves it
#: to 1e-13; 1e-13 set here gave the same perturbed pivots at every scale
#: tried (with the matching and the scaling off, a tangent times 1 to
#: 1e-14: 0, 1, 2, 6, 131 and 573 either way). Names of
#: nvmath.bindings.cudss.ConfigParam, listed in
#: docs/design/linear_solve.md, "Pinned cuDSS settings".
SETTINGS = {
    "REORDERING_ALG": 0,  # ReorderingAlg.DEFAULT
    "PIVOT_TYPE": 0,  # PivotType.PIVOT_AUTO
    "PIVOT_THRESHOLD": 1.0,
    "PIVOT_EPSILON": 1.0e-13,
    "PIVOT_EPSILON_ALG": 0,  # PivotEpsilonAlg.DEFAULT
    "IR_N_STEPS": 0,  # no refinement inside cuDSS: `check` refines
    "USE_SUPERPANELS": 1,
    "HYBRID_MEMORY_MODE": 0,
    "HYBRID_EXECUTE_MODE": 0,
    "DOWNCAST_FACTORS": 0,  # DowncastFactorsMode.DISABLED
    "EMULATION_MANTISSA_BIT_COUNT": 0,
    "MEMORY_OPTIMIZATION_SETTING": 0,  # MemoryOptimizationFlags.DEFAULT
    "FORCE_NONSYMMETRIC_MATCHING": 0,
    "FACTORIZATION_ALG": 0,  # FactorizationAlg.DEFAULT
    "SOLVE_ALG": 0,  # SolveAlg.DEFAULT
}

#: The pivot epsilon of FP32 factors: cuDSS's own default in single
#: precision (its documentation, "pivot epsilon": 1e-5 in single and 1e-13
#: in double precision), read back from an unpinned FP32 solver after its
#: factorization (cuDSS 1.0.0). An absolute value, which
#: means the same on every model because the matrix is scaled first
#: (`scale_held`). SETTINGS' 1e-13 is that of FP64 factors.
PIVOT_EPSILON_FP32 = 1.0e-5

#: What the parameters `pin_settings` does not set read back from a factored
#: solver of this package (cuDSS 1.0.0, nvmath-python 1.1.0): cuDSS's
#: defaults, but for HOST_NTHREADS, DEVICE_COUNT and DEVICE_INDICES, which
#: depend on how the solver was made. DEVICE_INDICES reads 0 on either card:
#: one device, the one the solver runs on, not its ordinal. With
#: `pin_settings`' values, the whole table a solver must read back
#: (`expected_config`).
READ_BACK = {
    "DEVICE_COUNT": 1,
    "DEVICE_INDICES": 0,
    "HOST_NTHREADS": -1,
    "HYBRID_DEVICE_MEMORY_LIMIT": -1,
    "IR_TOL": 0.0,
    "MAX_LU_NNZ": -1,
    "ND_NLEVELS": 10,
    "ND_UBFACTOR": 20,
    "SCHUR_MODE": 0,
    "SOLVE_MODE": 0,
    "UBATCH_INDEX": -1,
    "UBATCH_SIZE": 1,
    "USE_CUDA_REGISTER_MEMORY": 1,
    "DETERMINISTIC_MODE": 0,
}

#: The precision of the factors of the solvers made from here on, in this
#: module and in cudss_reuse.py: "float64", the default, or "float32" (a
#: choice of a run: `run(factor_dtype=...)`, `factor_dtype` of a run file,
#: `--factor-dtype`). With "float32" the matrix is scaled in FP64
#: (`scale_held`), a float32 copy of it is factored, and every solution is
#: tested in FP64 against the FP64 scaled matrix, with the thresholds of
#: FP32 factors (`guard_thresholds`). For exploration: the backward error
#: test does not bound the forward error, which on an ill-conditioned
#: tangent (a thin shell, tests/test_cudss_precision.py, Contraction) was
#: 20 % after one refinement while the solve passed its test; the
#: contraction of the refinement says so (CONTRACTION_TOL), and Newton's
#: FP64 residual is what keeps a run on its solution. A result to report is
#: made with FP64.
FACTOR_DTYPE = "float64"
FACTOR_DTYPES = ("float64", "float32")
#: Steps of iterative refinement after every direct back-solve, before the
#: backward error test: x += M^-1 (b - M x), the residual in FP64 against
#: the FP64 matrix, the correction on the factors at hand. 0, 1, or "auto"
#: with FP32 factors: refined until the forward error estimate is within
#: AUTO_TOL, and FP64 factors for the rest of the run where the refinement
#: stalls (`_refine_auto`); or "stagnation" with FP32 factors: refined until
#: the row-wise backward error stops improving, and that one solve redone
#: on FP64 factors where the refinement stalls (`refine_to_stagnation`,
#: `_solve_stagnation`). A choice of a run as FACTOR_DTYPE is (`refine`,
#: `--refine`); where it is not given it follows the factors
#: (`default_refine`): 0 with FP64 factors, 1 with FP32 factors, so FP32
#: without refinement, "auto" and "stagnation" are had only by asking for them.
#: Independent of the one refinement the backward error test makes of a
#: failing FP64 solution (`check`).
REFINE = 0
REFINES = (0, 1, "auto", "stagnation")
#: The values of REFINES that are rules of FP32 factors, not counts of steps.
REFINE_RULES = ("auto", "stagnation")

#: The backward error test with FP32 factors and one refinement (REFINE 1;
#: `guard_thresholds`): a solution is refused when a row's backward error
#: exceeds this, after the refinement, and it is not refined by the test.
#: Recorded on every solve of Parametric_Mitral, P2Prolapse_Mitral,
#: Dilation_Mitral and tv_small_deploy (`febio_warp` preset, "cudss",
#: 4,560 solves; cuDSS 1.0.0, Quadro RTX 8000): at most
#: 2.1e-8 after one step, where a singular solve sits near 1; FP64's 1e-6
#: and its near miss at 1e-9 would refuse or refine healthy FP32 solves.
FP32_ROWWISE_TOL = 1.0e-4
#: The same without refinement (REFINE 0). Recorded on the same solves: at
#: most 4.1e-5 (tv_small_deploy, 9 of its 460 solves above 1e-5; the
#: valves 2.8e-6 at most), so 1e-4 would sit within a factor 2.5 of a
#: healthy solve; 1e-3 is 25 times above the largest and three decades
#: below a singular one (docs/design/linear_solve.md, "FP32 factors"). A
#: run made so says "FP32 factors, no refinement" in its log.
FP32_ROWWISE_TOL_UNREFINED = 1.0e-3
#: The contraction of the last step of refinement, rho = ||r1||_inf /
#: ||r0||_inf, r0 the FP64 residual before the step and r1 after it, above
#: which the refinement is said not to converge. Refinement on factors of
#: precision u contracts by about cond(M) u per step (Higham, "Accuracy and
#: Stability of Numerical Algorithms", 2nd ed., section 12.1); a contraction
#: near 1 says the FP32 factors are too far from M for the step to help, and
#: then the forward error is not bounded by the backward error test, which a
#: solve may still pass. Measured (cuDSS 1.0.0, Quadro RTX
#: 8000): 0.28 to 0.64 on the tangent of a thin shell where the forward error
#: after one step was over 5 %, at most 2e-7 on a solid tangent, and at most 2.6e-3
#: on every solve of the four applications (docs/design/linear_solve.md, "FP32 factors").
#: A Newton solve above it is used, with a warning once per run and a
#: count (STATS "slow_refinements"): Newton's FP64 residual still holds the
#: run to its equations. Several right-hand sides above it (`back_solve_many`,
#: a sensitivity, with no Newton after it) are refused (CudssNumericalError).
CONTRACTION_TOL = 0.1
#: The contraction is measured only with FP32 factors, and only for the
#: columns whose residual before the step is above CONTRACTION_FLOOR times
#: their largest right-hand side entry: a residual already at FP64
#: round-off (unit round-off 1.1e-16; 4.4e-13 is 4,000 of it, the round-off
#: of a sum over a row of the valves' matrices) cannot contract, and its
#: ratio says nothing of the factors.
CONTRACTION_FLOOR = 4.4e-13
#: refine="auto" (`_refine_auto`). After step k the correction
#: dx_k = M32^-1 (b - M x_(k-1)) is measured against the solution,
#: delta_k = ||dx_k||_inf / ||x_k||_inf (the worst column), and the step
#: ratio is delta_k / delta_(k-1), with delta_0 = 1. Refinement on factors
#: of precision u converges as (cond(M) u)^k, so the step ratio measures the
#: factors for the right-hand side at hand, and the forward error after
#: step k is estimated as est_k = delta_k q / (1 - q), q the largest step
#: ratio seen. The residual's ratio (CONTRACTION_TOL) cannot do this: on the
#: thin shell (sh_cf_cantilever_quad4_t01_h05) the row-wise backward error
#: was 1e-7 after every step while the forward error was 0.44 before the
#: first step and 0.20 after it; the step ratio read 0.45 from the second
#: step on (docs/design/linear_solve.md, "Automatic refinement").
#: Refinement stops at est_k <= AUTO_TOL.
AUTO_TOL = 1.0e-6
#: A step ratio above this is a stall: the factors are too far from the
#: matrix (the shell needed about 16 steps to 1e-6 at 0.45), and the solver
#: factors the same scaled matrix in FP64 instead (`FactorOptions._fall_back`),
#: as does every cuDSS solver of the run after it. The four applications
#: measured step ratios of 2e-2 at most on their first tangents and 3e-5
#: on their Newton solves (cuDSS 1.0.0, Quadro RTX 8000).
STEP_RATIO_STALL = 0.1
#: The most steps "auto" takes; still above AUTO_TOL after them is a stall.
#: At a step ratio of 0.1 six steps reach 1e-6; Parametric_Mitral's first
#: tangent needs three.
AUTO_MAX_STEPS = 6
#: The fewest steps "auto" takes before it accepts a solution on its
#: estimate. After one step the step ratio is delta_1 itself, not a ratio of
#: two corrections: a slowly converging part of the error that is small in
#: the first correction is not seen. A stand-in with one such mode (step
#: ratio 0.45, a part 1e-4 of the right-hand side) was accepted after one
#: step at a forward error of 2.5e-5; the second step measures its ratio and
#: stalls. One more step costs about 1.5 ms on the valves. A correction at
#: round-off (STEP_FLOOR) ends the refinement at any step.
AUTO_MIN_STEPS = 2
#: A correction this small against the solution is FP64 round-off: the
#: refinement has converged, and its step ratio is not measured (it reads
#: 0.5 to 1.5 there on every matrix measured).
STEP_FLOOR = 1.0e-12
#: refine="stagnation" (`refine_to_stagnation`). Each step x += M32^-1 (b - M x),
#: the residual r in FP64, goes on while either of two measures is above its
#: floor: the normwise residual ||r||_2 above unit round-off times
#: (||M||_F ||x||_2 + ||b||_2), or the row-wise backward error
#: max_i |r_i| / (|M| |x| + |b|)_i (Oettli and Prager, as `check` measures
#: it; a row whose bound is zero counts its |r_i|) above NEAR_TOL; and while
#: each step halves one of the two. A step that makes both worse is not
#: kept. Refinement on factors of precision u contracts the residual by
#: about cond(M) u per step (Higham, "Accuracy and Stability of Numerical
#: Algorithms", 2nd ed., section 12.1): a first step that contracts it by
#: less than STAGNATION_STALL (or a value that is not finite) says the FP32
#: factors are too far from the matrix for this right-hand side, a
#: "contraction" stall, and the solve is redone on FP64 factors of the same
#: scaled matrix (`_redo_fp64`).
STAGNATION_STALL = 0.2
#: The most steps "stagnation" takes ("capped" where its measures are still
#: above their floors after them).
STAGNATION_MAX_STEPS = 12
#: A solution whose ||r||_2 / ||b||_2 is above this when the refinement
#: stops is a "residual" stall: it is kept, and the backward error test at
#: FP64's thresholds decides (`check`).
STAGNATION_ACCEPT = 1.0e-8
#: The unit round-off of FP64 (machine epsilon), of the normwise floor of
#: `refine_to_stagnation`.
EPS64 = 2.220446049250313e-16

#: refine="stagnation": the failed attempts of one time step before its
#: retries use FP64 factors (`attempt_failed`); a step's last allowed retry
#: uses them whatever the count. 1 moves the retries to FP64 after the
#: first failed attempt. A retry on FP32 factors keeps the run's FP32
#: solvers, analysis included, where FP32 retries converge; a step that
#: fails on them twice is one whose retries want FP64 factors. The default
#: of a run's `stagnation_fp64_after` (`stagnation_fp64_after_in_force`),
#: which sets it for that run only; a large value moves a step to FP64
#: factors on its last retry only.
STAGNATION_FP64_AFTER = 2

#: The analysis gate of "cudss-lazy" (cudss_reuse.LazyCudssSolver), a
#: choice of a run (`analysis_gate`), held for the run only
#: (`gate_in_force`). 0, the default, is the lazy rule itself: the analysis
#: is kept while every block of the matrix outside its pattern is zero, and
#: the matrix factored is the matrix given. A gate g > 0 keeps the analysis
#: as well where the blocks outside the pattern are not zero but small: the
#: Frobenius norm of those blocks is at most g times the norm of every block
#: outside the solver's first pattern (the blocks that contact added since
#: the start). They are then left out of the factored matrix, which is no
#: longer the tangent: Newton's residual is untouched, so a run converges to
#: the same equations within its tolerances, by other iterates. Exploration
#: only: gradients and several right-hand sides on such factors are refused
#: (`refuse_many_without_pivoting`, `refuse_gradient_without_pivoting`).
ANALYSIS_GATE = 0.0
#: How "cudss-lazy" pads the pattern of a new analysis, a choice of a run
#: (`pattern_pad`): "none", the default, analyses the matrix's own
#: pattern; "keep_last" its pattern united with the matrix's own pattern
#: at the analysis before (once, not accumulated), so that a contact pair
#: that moves back finds its blocks still there. The padded blocks are
#: zero, so the factored matrix is still the tangent: alone it is supported,
#: gradients included; beside a gate above 0, exploration only as the gate.
PATTERN_PAD = "none"
PATTERN_PADS = ("none", "keep_last")
#: The levels of cuDSS's nested dissection (its ND_NLEVELS, a performance
#: setting of the analysis: another value orders the matrix otherwise and
#: gives the same solution to round-off), or None: cuDSS's default, 10
#: (READ_BACK). A choice of a run (`nd_nlevels`). The best value depends on
#: the matrix and the card (docs/linear_solvers.md).
ND_NLEVELS = None
#: The largest value taken: 2^20 parts, more than the rows of any mesh here.
ND_NLEVELS_MAX = 20
#: What "cudss-lazy" does with the identity rows of the matrix, those of the
#: nodes constrained in all three components: "keep", the default, factors
#: them with the others; "leave_out" gives cuDSS the matrix without them
#: (cudss_reuse.LazyCudssSolver). The solution is the same, to round-off, and gradients
#: are allowed. A choice of a run (`constrained_rows`).
CONSTRAINED_ROWS = "keep"
CONSTRAINED_ROWS_CHOICES = ("keep", "leave_out")


def _fresh_refinement() -> dict:
    """A record of refinement as at the start of a run: the largest
    contraction, the solves above CONTRACTION_TOL, and whether the warning
    was given, once per run; for refine="auto", the solves by the steps they
    took (auto_steps[k] for k steps, 1 to AUTO_MAX_STEPS), the largest step
    ratio, the fallbacks to FP64 factors and their seconds, and whether the
    run has fallen back; for refine="stagnation", the solves by the steps they
    took (stagnation_steps[k], 0 to STAGNATION_MAX_STEPS), the contraction stalls
    (each redone on FP64 factors) and the seconds of the redos, the residual
    stalls, the solves capped at STAGNATION_MAX_STEPS, whether the time step
    being solved retries on FP64 factors, the time steps that did, and
    whether that was warned of (`attempt_failed`); the failed attempts of
    the time step being solved, and the contraction stalls and redos of the
    attempt being made (`attempt_failed`, `step_converged`); and for an
    analysis gate (ANALYSIS_GATE), the loads whose analysis the gate kept
    and the largest ratio it left out (cudss_reuse.LazyCudssSolver)."""
    return {
        "contraction_max": 0.0,
        "slow_refinements": 0,
        "said": False,
        "auto_steps": [0] * (AUTO_MAX_STEPS + 1),
        "step_ratio_max": 0.0,
        "fallbacks": 0,
        "seconds_fallback": 0.0,
        "fallen_back": False,
        "stagnation_steps": [0] * (STAGNATION_MAX_STEPS + 1),
        "stagnation_contraction_stalls": 0,
        "stagnation_residual_stalls": 0,
        "stagnation_capped": 0,
        "seconds_stagnation_redo": 0.0,
        "stagnation_fp64_step": False,
        "stagnation_fp64_steps": 0,
        "stagnation_said": False,
        "stagnation_failed_attempts": 0,
        "stagnation_attempt_stalls": 0,
        "stagnation_attempt_redos": 0,
        "gate_kept": 0,
        "gate_ratio_max": 0.0,
    }


#: The record of refinement (`_fresh_refinement`) of solves made outside a
#: run, and, once a run has ended, a copy of that run's own record
#: (`warp_linear.cudss_factors`). Inside a run, its solves count into the
#: run's record (`run_refinement`), not here.
RUN_REFINEMENT = _fresh_refinement()


def reset_run_refinement() -> None:
    """RUN_REFINEMENT as at the start of a run."""
    RUN_REFINEMENT.update(_fresh_refinement())


class RunOptions:
    """The factor options of one run and its record of refinement, made by
    `warp_linear.cudss_factors` and held for the length of the run in a
    context variable (`current_run`), not in the module: so a run in one
    thread does not see another's precision, counters or fallback, and the
    module's FACTOR_DTYPE and REFINE stay the defaults outside every run (an
    adjoint solved after the run, a solver made directly). `active` is
    False once the run has ended: its kept solvers may then be dropped
    (`evict_other_settings`, `warp_linear._drop_fallen_back_solvers`).

    What it does not make safe: two runs at once on one device, one system
    size and the same settings share one kept solver, whose factors the
    later factorization replaces (a factors object refuses a back-solve
    after that), and STATS is the process's. Nor cuDSS in threads at all:
    cuDSS is not thread-safe (its documentation, "Thread safety"), and
    nvmath-python 1.1's cuDSS interface fails in a thread other than the
    one that imported it. What the context makes safe is the rest: a run's
    choice and record do not reach code in another thread or after the
    run.

    `pivot` is the run's pivoting (a name of PIVOTS); None leaves PIVOT in
    force (`pivot_in_force`). `symmetric` is the run's matrix type: True
    for the symmetric indefinite type (LDL^T), False for GENERAL.
    `analysis_gate` and `pattern_pad` are the run's gate and padding of
    "cudss-lazy" (ANALYSIS_GATE, PATTERN_PAD; `gate_in_force`), and
    `stagnation_fp64_after` its count of refine="stagnation" (None:
    STAGNATION_FP64_AFTER; `stagnation_fp64_after_in_force`).
    `nd_nlevels` is its levels of cuDSS's nested dissection (None:
    ND_NLEVELS) and `constrained_rows` what "cudss-lazy" does with the
    identity rows (CONSTRAINED_ROWS)."""

    def __init__(
        self,
        factor_dtype: str,
        refine,
        pivot: str | None = None,
        symmetric: bool = False,
        analysis_gate: float = ANALYSIS_GATE,
        pattern_pad: str = PATTERN_PAD,
        stagnation_fp64_after: int | None = None,
        nd_nlevels: int | None = None,
        constrained_rows: str = CONSTRAINED_ROWS,
    ):
        self.factor_dtype, self.refine, self.pivot = factor_dtype, refine, pivot
        self.symmetric = bool(symmetric)
        self.analysis_gate, self.pattern_pad = float(analysis_gate), pattern_pad
        self.stagnation_fp64_after = stagnation_fp64_after
        self.nd_nlevels, self.constrained_rows = nd_nlevels, constrained_rows
        self.refinement = _fresh_refinement()
        self.active = True


_RUN: contextvars.ContextVar = contextvars.ContextVar("febio_warp_cudss_run", default=None)


def current_run() -> RunOptions | None:
    """The run in progress in this thread's context (`RunOptions`), or None."""
    return _RUN.get()


def run_refinement() -> dict:
    """The record of refinement solves count into: the run's in progress,
    else RUN_REFINEMENT."""
    run = _RUN.get()
    return RUN_REFINEMENT if run is None else run.refinement


def factor_options() -> tuple:
    """(factor_dtype, refine) in force: the run's in progress
    (`current_run`), else the module's FACTOR_DTYPE and REFINE."""
    run = _RUN.get()
    return (FACTOR_DTYPE, REFINE) if run is None else (run.factor_dtype, run.refine)


def pivot_in_force() -> str:
    """The pivoting in force: the run's in progress (`current_run`), where
    it gives one, else the module's PIVOT."""
    run = _RUN.get()
    return PIVOT if run is None or run.pivot is None else run.pivot


def symmetric_in_force() -> bool:
    """Whether the solvers made now are of the symmetric type (LDL^T): the
    run's in progress (`current_run`), else False, GENERAL."""
    run = _RUN.get()
    return False if run is None else run.symmetric


def gate_in_force() -> tuple:
    """(analysis_gate, pattern_pad) of the "cudss-lazy" solvers made now:
    the run's in progress (`current_run`), else ANALYSIS_GATE and
    PATTERN_PAD."""
    run = _RUN.get()
    return (ANALYSIS_GATE, PATTERN_PAD) if run is None else (run.analysis_gate, run.pattern_pad)


def nd_nlevels_in_force() -> int | None:
    """The levels of cuDSS's nested dissection of the solvers made now: the
    run's in progress, where it gives them, else ND_NLEVELS (None: cuDSS's
    default)."""
    run = _RUN.get()
    return ND_NLEVELS if run is None or run.nd_nlevels is None else run.nd_nlevels


def constrained_rows_in_force() -> str:
    """What the "cudss-lazy" solvers made now do with the identity rows: the
    run's in progress, else CONSTRAINED_ROWS."""
    run = _RUN.get()
    return CONSTRAINED_ROWS if run is None else run.constrained_rows


def stagnation_fp64_after_in_force() -> int:
    """The failed attempts of a time step after which refine="stagnation"
    retries it on FP64 factors (`attempt_failed`): the run's in progress,
    where it gives one, else STAGNATION_FP64_AFTER."""
    run = _RUN.get()
    return STAGNATION_FP64_AFTER if run is None or run.stagnation_fp64_after is None else run.stagnation_fp64_after


def is_gated(analysis_gate, pattern_pad) -> bool:
    """Whether a gate and a padding are other than the lazy rule's (a gate
    above 0, or a padding other than "none"): choices of "cudss-lazy"
    only. Of the two, only a gate above 0 is exploration only
    (`leaves_out_blocks`); a padding alone adds zero blocks."""
    return analysis_gate != 0.0 or pattern_pad != "none"


def leaves_out_blocks(analysis_gate) -> bool:
    """Whether the factored matrix can leave out blocks of the tangent: an
    analysis gate above 0. The padding adds zero blocks only, so with a
    gate of 0 the factored matrix is the tangent, as with "cudss-lazy",
    "cudss-padded" and contact_pattern="neighbours"."""
    return analysis_gate > 0.0


def check_gate(analysis_gate, pattern_pad, name: str = "analysis_gate") -> None:
    """Raise ValueError unless `analysis_gate` is a finite number >= 0 (not
    a bool) and `pattern_pad` one of PATTERN_PADS; `name` is what the
    message calls the gate."""
    if isinstance(analysis_gate, bool) or not isinstance(analysis_gate, (int, float)):
        raise ValueError(f"{name} is {analysis_gate!r}; it is a number >= 0")
    if not (math.isfinite(analysis_gate) and analysis_gate >= 0.0):
        raise ValueError(f"{name} is {analysis_gate!r}; it is a number >= 0")
    if pattern_pad not in PATTERN_PADS:
        raise ValueError(f"pattern_pad is {pattern_pad!r}; it is one of {', '.join(PATTERN_PADS)}")


def check_stagnation_fp64_after(value, name: str = "stagnation_fp64_after") -> None:
    """Raise ValueError unless `value` is an int >= 1 (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} is {value!r}; it is a whole number >= 1")


def check_nd_nlevels(value, name: str = "nd_nlevels") -> None:
    """Raise ValueError unless `value` is an int from 1 to ND_NLEVELS_MAX (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ND_NLEVELS_MAX:
        raise ValueError(f"{name} is {value!r}; it is a whole number from 1 to {ND_NLEVELS_MAX}")


def check_constrained_rows(value, name: str = "constrained_rows") -> None:
    """Raise ValueError unless `value` is one of CONSTRAINED_ROWS_CHOICES."""
    if value not in CONSTRAINED_ROWS_CHOICES:
        raise ValueError(f"{name} is {value!r}; it is one of {', '.join(CONSTRAINED_ROWS_CHOICES)}")


def check_lazy_options(
    method: str,
    refine,
    analysis_gate=None,
    pattern_pad=None,
    stagnation_fp64_after=None,
    nd_nlevels=None,
    constrained_rows=None,
) -> None:
    """Raise ValueError where the gate, the padding or the count of
    refine="stagnation" of a run (None: not given) are out of range
    (`check_gate`, `check_stagnation_fp64_after`), or given where they do
    nothing: a gate above 0 or a padding other than "none" with a linear
    solver other than "cudss-lazy" (`method`, the one the run solves
    with), and a `stagnation_fp64_after` with a refinement (`refine`,
    resolved) other than "stagnation". The same for the levels of cuDSS's
    nested dissection (`check_nd_nlevels`), which any cuDSS method takes
    ("auto" is left to the run, which knows the device), and for
    `constrained_rows` (`check_constrained_rows`), "leave_out" being
    "cudss-lazy"'s."""
    if nd_nlevels is not None:
        check_nd_nlevels(nd_nlevels)
        if method != "auto" and not method.startswith("cudss"):
            raise ValueError(
                f"nd_nlevels={nd_nlevels} is a choice of the cuDSS linear solvers; the run solves with {method!r}"
            )
    if constrained_rows is not None:
        check_constrained_rows(constrained_rows)
        if constrained_rows != "keep" and method != "cudss-lazy":
            raise ValueError(
                f'constrained_rows="{constrained_rows}" is a choice of the linear solver "cudss-lazy"; '
                f"the run solves with {method!r}"
            )
    if analysis_gate is not None or pattern_pad is not None:
        gate = ANALYSIS_GATE if analysis_gate is None else analysis_gate
        pad = PATTERN_PAD if pattern_pad is None else pattern_pad
        check_gate(gate, pad)
        if is_gated(gate, pad) and method != "cudss-lazy":
            raise ValueError(
                f'analysis_gate={gate!r} and pattern_pad="{pad}" are choices of the linear solver "cudss-lazy"; '
                f"the run solves with {method!r}"
            )
    if stagnation_fp64_after is not None:
        check_stagnation_fp64_after(stagnation_fp64_after)
        if refine != "stagnation":
            raise ValueError(
                f'stagnation_fp64_after is a choice of refine "stagnation"; the run refines with {refine!r}'
            )


def check_symmetric(symmetric, name: str = "symmetric") -> None:
    """Raise ValueError unless `symmetric` is a bool; `name` is what the
    message calls it."""
    if not isinstance(symmetric, bool):
        raise ValueError(f"{name} is {symmetric!r}; it is true or false")


def check_pivot(pivot: str, name: str = "pivot") -> None:
    """Raise ValueError unless `pivot` is one of PIVOTS; `name` is what the
    message calls it. The one check of a pivoting: a run, a run file, the
    command line, the sweep, `cudss_factors` and the settings of a solver
    all come here. Any of them goes with FP32 factors and any refinement,
    for exploration only (`PIVOT`)."""
    if pivot not in PIVOTS:
        raise ValueError(f"{name} is {pivot!r}; it is one of {', '.join(PIVOTS)}")


def inexact_reasons(what: str, pivot, refine, analysis_gate=ANALYSIS_GATE, factor_dtype="float64") -> list:
    """Why `what`, a solve with no Newton iteration after it to correct the
    solution (a gradient, several right-hand sides), is refused under these
    settings of a cuDSS solver: one message each, none where the factors are
    those of the tangent, in FP64, made as cuDSS makes them. The one list of
    these tests: `refuse_gradient_without_pivoting`,
    `refuse_many_without_pivoting` and the gradient guard of a run
    (run_record.py) all call it.

    A pivoting other than AUTO and refine="stagnation" are for exploration
    until a gradient check passes with them. An analysis gate above 0
    (`leaves_out_blocks`) may leave blocks of the tangent out of the factored
    matrix; a padding adds zero blocks only and is not asked. FP32 factors,
    whatever the refinement: the backward error test does not bound the
    forward error on an ill-conditioned tangent (docs/design/linear_solve.md,
    "FP32 factors"); a Newton step is corrected by the FP64 residual of the
    next, a gradient by nothing."""
    reasons = []
    if pivot != "AUTO":
        reasons.append(
            f"{what} is refused with pivot {pivot!r}: a pivoting other than "
            '"AUTO" is for exploration of the forward run until a gradient check passes without pivoting'
        )
    if refine == "stagnation":
        reasons.append(
            f'{what} is refused with refine "stagnation": the refinement of FP32 factors to stagnation is for '
            "exploration of the forward run until a gradient check passes with it"
        )
    if leaves_out_blocks(analysis_gate):
        reasons.append(
            f"{what} is refused with analysis_gate {analysis_gate:g}: the matrix factored may leave out the "
            "blocks outside the analysed pattern that the gate let pass; a gate above 0 is for exploration of "
            "the forward run"
        )
    if factor_dtype == "float32":
        reasons.append(
            f"{what} is refused with FP32 factors: the backward error test does not bound their forward error, and "
            "no Newton iteration corrects a gradient; FP32 factors are for exploration of the forward run. "
            'Solve the gradient with factor_dtype "float64"'
        )
    return reasons


def _pinned_pivot(owner):
    """The pivoting the factors of `owner` were made with (its nvmath
    DirectSolver `owner.solver`, `pinned` by `make_solver`), or None where
    there is no record of it (not made by `make_solver`, or no solver)."""
    pinned = getattr(getattr(owner, "solver", None), "pinned", None)
    return pinned.get("pivot") if isinstance(pinned, dict) else None


def refuse_many_without_pivoting(owner) -> None:
    """Raise CudssNumericalError unless the factors of `owner` were made
    with cuDSS's AUTO pivoting (`_pinned_pivot`): several right-hand sides
    are an adjoint or a sensitivity, with no Newton iteration after them
    to correct a solution, so a pivoting other than AUTO is for
    exploration of the forward run only until a gradient check passes
    without pivoting. A solver with no record of its pivoting is refused
    as well: it fails closed. Refused as well on a solver made with
    refine="stagnation", and on one with an analysis gate above 0
    (`inexact_reasons`; FP32 factors are not asked here: `CONTRACTION_TOL`)."""
    for reason in inexact_reasons(
        "back_solve_many on factors",
        _pinned_pivot(owner),
        getattr(owner, "refine", None),
        getattr(owner, "analysis_gate", ANALYSIS_GATE),
    ):
        raise CudssNumericalError(reason)


def refuse_gradient_without_pivoting(what: str = "a gradient", owner=None) -> None:
    """Raise CudssNumericalError where an entry of a gradient (the adjoint,
    the sweep over steps, a sensitivity) would solve on factors made
    without cuDSS's AUTO pivoting; `what` names the entry in the message.

    With `owner`, a cuDSS solver at hand (what `CudssFactors.solver`
    holds), the pivoting is the one its factors were made with
    (`_pinned_pivot`), whatever is in force now; a solver with no record
    of it is refused (it fails closed). Without one, where the entry
    refuses up front before it has factored anything, the pivoting is the
    one in force (`pivot_in_force`), under which its solvers would be
    made: the entries solve one right-hand side at a time as well, which
    `refuse_many_without_pivoting` does not see. A run's `pivot` does not
    reach a gradient taken after the run, outside its context.

    The same for refine="stagnation", for an analysis gate above 0 (a
    padding alone is allowed) and for FP32 factors with any refinement
    (`inexact_reasons`): those of the solver at hand, else those in force
    (`factor_options`, `gate_in_force`); a solver at hand
    of refine="auto" that fell back to FP64 factors is allowed.
    `back_solve_many` itself is not refused on FP32 factors: it has a test
    of the refinement's contraction (`CONTRACTION_TOL`)."""
    if owner is None:
        factor_dtype, refine = factor_options()
        settings = (pivot_in_force(), refine, gate_in_force()[0], factor_dtype)
    else:
        settings = (
            _pinned_pivot(owner),
            getattr(owner, "refine", None),
            getattr(owner, "analysis_gate", ANALYSIS_GATE),
            getattr(owner, "factor_dtype", "float64"),
        )
    for reason in inexact_reasons(what, *settings):
        raise CudssNumericalError(reason)


#: The symmetric type (`symmetric=True`) factors the lower triangle only, so
#: a matrix that is not symmetric would be solved wrong without a sign: its
#: symmetry ||M - M^T||_F / ||M||_F is checked at each analysis, at every
#: SYMMETRY_EVERY-th factorization and before several right-hand sides on
#: the same factors, and a matrix above SYMMETRY_TOL is refused
#: (ValueError), which ends a run: it is not a failed attempt to retry. The
#: backward error test, against the full matrix, catches a larger asymmetry
#: at every solve as well.
SYMMETRY_TOL = 1.0e-10
SYMMETRY_EVERY = 20


def settings_key() -> tuple:
    """The settings a kept solver was made with, appended to the key of
    every registry of cuDSS solvers (this module's, cudss_reuse.py's, and
    any of a package built on them), so that a solver made under one
    setting is not handed out under another: the type in force
    (`symmetric_in_force`: the run's, else GENERAL), MATCHING, the
    pivoting in force (`pivot_in_force`: the run's, else PIVOT),
    DETERMINISTIC, and the factor options in force (`factor_options`: the
    run's, else FACTOR_DTYPE and REFINE); before them the analysis gate
    and padding in force (`gate_in_force`), so that a "cudss-lazy" solver
    made with one gate is not handed out under another; and first of all
    the levels of the dissection and the treatment of the identity rows
    (`nd_nlevels_in_force`, `constrained_rows_in_force`). A new setting is
    added here, once, at the front, so that the entries counted from the
    end keep their places. A registry makes its solvers of the type in
    force; one that makes them of another type adds `symmetric` to its own
    key."""
    return (
        nd_nlevels_in_force(),
        constrained_rows_in_force(),
        *gate_in_force(),
        symmetric_in_force(),
        MATCHING,
        pivot_in_force(),
        DETERMINISTIC,
        *factor_options(),
    )


#: The number of entries `settings_key` appends to a cache's key.
SETTINGS_KEY_LENGTH = 10


def evict_other_settings(solvers: dict, key: tuple) -> None:
    """Before a solver is made under `key` in the cache `solvers`, drop the
    solvers kept there for the same device and size (the first two entries
    of the key) under other settings (its last SETTINGS_KEY_LENGTH
    entries), unless a run in progress made them (`RunOptions.active`): so
    an FP64 solve after an FP32 run does not hold two analyses and two sets
    of factors of one size on the card, while runs of one setting in a row
    keep their analysis. A registry of a package built on this module may
    call it the same way."""
    settings = key[-SETTINGS_KEY_LENGTH:]
    for kept_key, kept in list(solvers.items()):
        if kept_key[:2] != key[:2] or kept_key[-SETTINGS_KEY_LENGTH:] == settings:
            continue
        run = getattr(kept, "run", None)
        if run is not None and run.active:
            continue
        discard(kept, solvers)


def default_refine(factor_dtype: str) -> int:
    """The steps of refinement where a run names its factors' precision and
    not its refinement: 1 with FP32 factors, whose forward error one step
    of refinement reduces by orders on an ill-conditioned tangent
    (docs/design/linear_solve.md, "FP32 factors"); 0 with FP64 factors."""
    return 1 if factor_dtype == "float32" else 0


def resolve_factor_options(factor_dtype: str | None, refine: int | None) -> tuple:
    """(factor_dtype, refine) of a choice where None is not given: the
    factor options in force (`factor_options`: the run's in progress, else
    the module's FACTOR_DTYPE and REFINE) where neither is given; else the
    precision given, with `default_refine` of it where the refinement is
    not."""
    dtype_now, refine_now = factor_options()
    if refine is None:
        refine = refine_now if factor_dtype is None else default_refine(factor_dtype)
    return (dtype_now if factor_dtype is None else factor_dtype), refine


def check_factor_options(factor_dtype: str, refine) -> None:
    """Raise ValueError unless `factor_dtype` is in FACTOR_DTYPES and
    `refine` in REFINES, "auto" and "stagnation" with "float32" only."""
    if factor_dtype not in FACTOR_DTYPES:
        raise ValueError(f"factor_dtype is {factor_dtype!r}; it is one of {', '.join(FACTOR_DTYPES)}")
    if isinstance(refine, bool) or refine not in REFINES:
        raise ValueError(f"refine is {refine!r}; it is one of {', '.join(map(str, REFINES))}")
    if refine in REFINE_RULES and factor_dtype != "float32":
        raise ValueError(f'refine "{refine}" is a choice of FP32 factors: factor_dtype "float32"')


def guard_thresholds(factor_dtype: str, refine) -> tuple:
    """(rowwise_tol, near_tol, guard_refines) of the backward error test
    (`check`) of a solver with factors of `factor_dtype` and `refine` steps
    of refinement: FP64's ROWWISE_TOL and NEAR_TOL with the test's own
    refinement; for FP32 factors FP32_ROWWISE_TOL (after a refinement) or
    FP32_ROWWISE_TOL_UNREFINED, with no near miss and no refinement by the
    test; for refine="stagnation", whose rule refines to FP64's row-wise
    measure, FP64's."""
    if factor_dtype == "float64" or refine == "stagnation":
        return ROWWISE_TOL, NEAR_TOL, True
    tol = FP32_ROWWISE_TOL if refine != 0 else FP32_ROWWISE_TOL_UNREFINED
    return tol, tol, False


def refinement_summary() -> str | None:
    """The line of a run's log on its refinement on FP32 factors
    (`run_refinement`: the run's in progress, else RUN_REFINEMENT), or None
    if it measured none."""
    run = run_refinement()
    if any(run["stagnation_steps"]):
        steps = ", ".join(f"{k}: {n}" for k, n in enumerate(run["stagnation_steps"]) if n)
        return (
            f'FP32 refinement "stagnation": solves by steps {steps}; {run["stagnation_contraction_stalls"]} contraction '
            f"stalls redone on FP64 factors ({run['seconds_stagnation_redo']:.2f} s); "
            f"{run['stagnation_residual_stalls']} residual stalls; {run['stagnation_capped']} capped at "
            f"{STAGNATION_MAX_STEPS} steps; {run['stagnation_fp64_steps']} time steps retried on FP64 factors"
        )
    if any(run["auto_steps"]) or run["fallbacks"]:
        steps = ", ".join(f"{k}: {n}" for k, n in enumerate(run["auto_steps"]) if k and n) or "none"
        return (
            f"FP32 refinement to {AUTO_TOL:g}: solves by steps {steps}; largest step ratio "
            f"{run['step_ratio_max']:.2g}; {run['fallbacks']} fallbacks to FP64 factors "
            f"({run['seconds_fallback']:.2f} s)"
        )
    if not (run["contraction_max"] > 0.0 or run["slow_refinements"]):
        return None
    return (
        f"FP32 refinement: largest contraction {run['contraction_max']:.2g}; "
        f"{run['slow_refinements']} solves above {CONTRACTION_TOL}"
    )


def pivot_label(pivot: str) -> str:
    """What a run's log adds for its pivoting: nothing with "AUTO", ", no
    pivoting, exploration only" with "NONE", else ', pivot "<name>",
    exploration only'."""
    if pivot == "AUTO":
        return ""
    return (", no pivoting" if pivot == "NONE" else f', pivot "{pivot}"') + ", exploration only"


def symmetric_label(symmetric: bool) -> str:
    """What a run's log adds for its matrix type: nothing for GENERAL,
    ", symmetric LDL^T" for the symmetric type."""
    return ", symmetric LDL^T" if symmetric else ""


def gate_label(
    analysis_gate=ANALYSIS_GATE,
    pattern_pad=PATTERN_PAD,
    stagnation_fp64_after=None,
    nd_nlevels=None,
    constrained_rows=CONSTRAINED_ROWS,
) -> str:
    """What a run's log adds for the analysis gate and padding of
    "cudss-lazy" and the count of refine="stagnation": nothing for the
    defaults (gate 0, padding "none", count not given); else ", analysis
    gate 0.1", ', pattern pad "keep_last"', ", exploration only" with a
    gate above 0 (a padding alone adds zero blocks), and
    ", FP64 retries after 3 failed attempts"; then the levels of the
    dissection where given (", 13 dissection levels") and ", constrained
    rows left out"."""
    said = ""
    if analysis_gate != 0.0:
        said += f", analysis gate {analysis_gate:g}"
    if pattern_pad != "none":
        said += f', pattern pad "{pattern_pad}"'
    if leaves_out_blocks(analysis_gate):
        said += ", exploration only"
    if stagnation_fp64_after is not None:
        said += f", FP64 retries after {stagnation_fp64_after} failed attempts"
    if nd_nlevels is not None:
        said += f", {nd_nlevels} dissection levels"
    if constrained_rows != "keep":
        said += ", constrained rows left out"
    return said


def gate_summary() -> str | None:
    """The line of a run's log on its analysis gate (`run_refinement`), or
    None where no load was kept by it."""
    run = run_refinement()
    if not run["gate_kept"]:
        return None
    return (
        f"analysis gate: {run['gate_kept']} loads kept their analysis with nonzero blocks left out; largest "
        f"ratio left out {run['gate_ratio_max']:.3g}"
    )


def precision_label(
    factor_dtype: str,
    refine,
    pivot: str = "AUTO",
    symmetric: bool = False,
    analysis_gate=ANALYSIS_GATE,
    pattern_pad=PATTERN_PAD,
    stagnation_fp64_after=None,
    nd_nlevels=None,
    constrained_rows=CONSTRAINED_ROWS,
) -> str:
    """How a run's log names its factors: "FP32 factors, no refinement",
    "FP32 factors, 1 refinement in FP64", the same for FP64, and "FP32
    factors, refinement in FP64 to 1e-06, FP64 factors on a stall", and
    'FP32 factors, refine "stagnation" in FP64, an FP64 redo of a stalled
    solve'; then
    the pivoting where it is not "AUTO" (`pivot_label`), the symmetric
    type where it is asked for (`symmetric_label`), and the gate, padding,
    count of "stagnation", dissection levels and identity rows where they
    are not the defaults (`gate_label`)."""
    if refine == "auto":
        head = f"FP32 factors, refinement in FP64 to {AUTO_TOL:g}, FP64 factors on a stall"
    elif refine == "stagnation":
        head = 'FP32 factors, refine "stagnation" in FP64, an FP64 redo of a stalled solve'
    else:
        head = "FP32 factors" if factor_dtype == "float32" else "FP64 factors"
        head += ", no refinement" if refine == 0 else f", {refine} refinement in FP64"
    tail = gate_label(analysis_gate, pattern_pad, stagnation_fp64_after, nd_nlevels, constrained_rows)
    return head + pivot_label(pivot) + symmetric_label(symmetric) + tail


#: Set once the one-column path of the deterministic mode has been reported.
_said_one_column = False

#: The backward error test of every direct back-solve, in this module and in
#: cudss_reuse.py (`check`). A solution x of M x = b, with M the matrix whose
#: factors the solver holds, passes when every row i has
#:
#:     |M x - b|_i <= ROWWISE_TOL * (|M| |x| + |b|)_i
#:
#: the componentwise backward error of Oettli and Prager (Numer. Math. 6,
#: 1964; Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed.,
#: theorem 7.3), taken row by row, with 0/0 passing. A row with a
#: non-finite residual or bound fails, so NaN and infinity fail. Why row by
#: row and not normwise: with the matching off, cuDSS perturbs a zero pivot
#: and returns a finite x; on a matrix with an exactly zero row its normwise
#: backward error ||M x - b|| / (||M|| ||x|| + ||b||) was measured at 1e-13,
#: like a healthy solve, and its row-wise one at 1.0 (measured with cuDSS
#: 1.0.0, Quadro RTX 8000). With the matching on (cuDSS 1.0's default), such a
#: matrix gave a non-finite x in 22 of 46
#: singular solves of the same tests, and a finite x with row-wise error 1.0
#: in the other 24, which a test of finiteness alone lets through. Healthy
#: solves measured there: at most 5.4e-11 row-wise over 478 small inputs and
#: 1.2e-13 over four valve and device runs. FEBio has no counterpart: its
#: direct solvers return what Pardiso returns.
#:
#: A finite solution that fails is refined once on the same factors,
#: x += M^-1 (b - M x), and tested again; it raises only if it fails again.
#: LU is backward stable normwise, not row by row: on badly scaled rows a
#: correct solution can fail (the beam tests: rows with b_i = 0 and a bound
#: (|M| |x| + |b|)_i 1e-32 to 1e-29 of the largest, row-wise errors up to
#: 3.6e-4 from cuDSS and up to 7.2e-4 from SciPy's SuperLU on the same
#: systems, every solution within 1e-12 of SciPy's), and one step of
#: refinement in working precision makes the solve row-wise stable (Skeel,
#: Math. Comp. 35, 1980; Higham, chapter 12): there it gave 2e-16. A zero
#: row with b_i not zero stays at 1.0, which refinement cannot change.
#: FEBio's Pardiso allows one step of refinement too (m_iparm[7] = 1,
#: NumCore/PardisoSolver.cpp, FEBio 4.13). A non-finite solution is not
#: refined. A solution that still fails after the refinement is refused.
ROWWISE_TOL = 1.0e-6
#: A row above this, and within ROWWISE_TOL, is a near miss: the solution is
#: refined once as a failing one is (healthy solves measured 7e-11 at most,
#: so this is rare; in the beam tests, after the scaling, solves landed at
#: 4.6e-7 to 9.8e-7 and were left there without it), and a row still above
#: it after that is counted (STATS["near_misses"]) and accepted.
NEAR_TOL = 1.0e-9
#: The underflow allowance of the test, absolute and per row: a row passes when
#: |M x - b|_i <= ROWWISE_TOL (|M| |x| + |b|)_i + UNDERFLOW (and is no near
#: miss within NEAR_TOL's bound plus the same). The smallest normal FP64
#: number. Below it a number loses its relative precision (the spacing is
#: 4.9e-324 throughout), and in a row of scale below about 2.5e-318 the bound
#: rounds to zero: the test asks for a residual of exactly zero, which no
#: refinement gives. That happens in a
#: model that comes to rest with no load: every solve shrinks the right-hand
#: side by about 13 decades, to 1e-320 (or rows with b_i = 0 have couplings
#: that small beside a b of 1e-160), and healthy solutions with residuals of
#: 1 to 5 times 4.9e-324 were refused at every cut of the time step (a wire
#: released by a rigid cylinder, 11 runs of 11; tests/test_idle_dynamic_step.py,
#: ReleasedWireTests). It decides nothing in a row whose bound is above it by the
#: precision of FP64: |M| |x| + |b| above about 1e-286 for ROWWISE_TOL, 1e-283
#: for NEAR_TOL. Each product that underflows adds an absolute
#: error of up to half the smallest number (Higham, chapter 2). FP32 factors leave
#: their range at 1e-38 already and are not covered.
UNDERFLOW = 2.2250738585072014e-308

#: Counters, for measurements: analyses (reordering and symbolic
#: factorization) by CudssSolver, and the seconds in them; the backward
#: error test (`check`): the columns tested, the back-solves that failed it,
#: the rows that passed above NEAR_TOL, the largest finite row-wise error
#: and the largest normwise error (recorded only), and the seconds in the
#: test; the factorizations in which cuDSS perturbed pivots and the most it
#: perturbed in one, and those made with a pivoting other than AUTO
#: (unpivoted_factorizations, `count_pivots`); the tests that refined once and
#: their columns, and the largest row-wise error before the refinement.
#: check_failures counts the raises; near_misses and rowwise_max are of the
#: solution accepted; the factorizations scaled (`scale_held`) and the
#: seconds in the scaling. With refine="stagnation" (`_solve_stagnation`): the
#: solves refined by its rule, their steps in all and the most in one, the
#: contraction stalls (each redone on FP64 factors), the residual stalls,
#: the solves capped at STAGNATION_MAX_STEPS, the FP64 factorizations of the
#: redos and the seconds in the redos, and the time steps whose retries
#: went on with FP64 factors (`attempt_failed`); the failed attempts in all,
#: and of each failed attempt, in order, its contraction stalls and its
#: redos (lists, recorded only). Shared by both cuDSS modules.
STATS = {
    "analyses": 0,
    "seconds_analysis": 0.0,
    "checked_columns": 0,
    "check_failures": 0,
    "near_misses": 0,
    "rowwise_max": 0.0,
    "normwise_max": 0.0,
    "seconds_check": 0.0,
    "perturbed_factorizations": 0,
    "npivots_max": 0,
    "unpivoted_factorizations": 0,
    "refined_solves": 0,
    "refined_columns": 0,
    "refined_rowwise_max": 0.0,
    "scalings": 0,
    "seconds_scale": 0.0,
    "contraction_max": 0.0,
    "slow_refinements": 0,
    "auto_solves": 0,
    "auto_steps": 0,
    "auto_steps_max": 0,
    "step_ratio_max": 0.0,
    "fallbacks": 0,
    "seconds_fallback": 0.0,
    "stagnation_solves": 0,
    "stagnation_steps": 0,
    "stagnation_steps_max": 0,
    "stagnation_contraction_stalls": 0,
    "stagnation_residual_stalls": 0,
    "stagnation_capped": 0,
    "stagnation_redo_factorizations": 0,
    "stagnation_seconds_redo": 0.0,
    "stagnation_attempt_fallbacks": 0,
    "stagnation_failed_attempts_total": 0,
    "stagnation_attempt_contraction_stalls": [],
    "stagnation_attempt_redos": [],
}


def reset_stats() -> None:
    for k, value in STATS.items():
        STATS[k] = [] if isinstance(value, list) else 0 if isinstance(value, int) else 0.0


class CudssRefinementWarning(RuntimeWarning):
    """A step of refinement of a solution on FP32 factors contracted the
    residual by less than CONTRACTION_TOL asks: the solution passed the
    backward error test, and its forward error may be large."""


class CudssFallbackWarning(RuntimeWarning):
    """With refine="auto", a refinement on FP32 factors stalled
    (STEP_RATIO_STALL, AUTO_MAX_STEPS): the run goes on with FP64 factors."""


class _Stall(Exception):
    """A refinement on FP32 factors that does not converge fast enough (`_refine_auto`)."""


class CudssPivotWarning(RuntimeWarning):
    """cuDSS perturbed one or more pivots of a factorization (its npivots,
    CUDSS_DATA_NPIVOTS). The backward error test decides whether a solution
    on those factors is used; this only says that it happened."""


@wp.kernel(enable_backward=False)
def _backward_error_rows(
    n: int,
    indptr: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    b: wp.array(dtype=wp.float64),
    tol: wp.float64,
    near: wp.float64,
    rowwise: int,
    counts: wp.array(dtype=wp.float64),
    maxima: wp.array(dtype=wp.float64),
):
    """One thread per row i and column j of X (CSR M, n rows; X and B of
    shape (n, k), column-major, flattened). With r = |M x - b|_i,
    s = (|M| |x| + |b|)_i and u = UNDERFLOW: counts[0] counts the failing
    rows (a non-finite r or s, and with `rowwise` r > tol s + u), counts[1]
    the rows above near s + u that pass, counts[2] the rows with a non-finite
    r or s; maxima[0] is the largest finite r / s of the rows with r > u (0
    without one), and per column j, maxima[1 + 4j : 5 + 4j] are the
    largest r, row sum of |M|, |x| and |b|, for the normwise error.
    A count, not a maximum, decides: an atomic maximum does not carry NaN.
    Counts and maxima are two arrays (two parts of one buffer) so that the
    kernel compiles in Warp's deterministic mode, which refuses an array
    that takes both atomic additions and atomic maxima."""
    i, j = wp.tid()
    o = j * n
    r = -b[o + i]
    s = wp.abs(b[o + i])
    m = wp.float64(0.0)
    for k in range(indptr[i], indptr[i + 1]):
        v = values[k]
        xv = x[o + indices[k]]
        r += v * xv
        s += wp.abs(v) * wp.abs(xv)
        m += wp.abs(v)
    r = wp.abs(r)
    finite = wp.isfinite(r) and wp.isfinite(s)
    if not finite:
        wp.atomic_add(counts, 0, wp.float64(1.0))
        wp.atomic_add(counts, 2, wp.float64(1.0))
    elif rowwise != 0 and not (r <= tol * s + wp.float64(UNDERFLOW)):
        wp.atomic_add(counts, 0, wp.float64(1.0))
    elif rowwise != 0 and not (r <= near * s + wp.float64(UNDERFLOW)):
        wp.atomic_add(counts, 1, wp.float64(1.0))
    if finite and r > wp.float64(UNDERFLOW):
        wp.atomic_max(maxima, 0, r / s)
    wp.atomic_max(maxima, 1 + 4 * j, r)
    wp.atomic_max(maxima, 2 + 4 * j, m)
    wp.atomic_max(maxima, 3 + 4 * j, wp.abs(x[o + i]))
    wp.atomic_max(maxima, 4 + 4 * j, wp.abs(b[o + i]))


def _view(a, dtype, device):
    """A Warp array on the memory of a contiguous CuPy array, without a copy."""
    return wp.array(ptr=a.data.ptr, dtype=dtype, shape=(a.size,), device=device)


def _views(owner, matrix):
    """(matrix, indptr, indices, data): Warp views of a CuPy CSR matrix of
    the solver object `owner`, kept in `owner._check_views`. The views live
    as long as the solver's arrays: the values are rewritten in place at
    every factorization, the pattern at a new plan."""
    views = owner._check_views.get(id(matrix))
    if views is None or views[0] is not matrix:
        views = (
            matrix,
            _view(matrix.indptr, wp.int32, owner.device),
            _view(matrix.indices, wp.int32, owner.device),
            _view(matrix.data, wp.float64, owner.device),
        )
        owner._check_views[id(matrix)] = views
    return views


#: Sweeps of the equilibration in `scale_held`.
SCALE_SWEEPS = 4


@wp.kernel(enable_backward=False)
def _row_scale(
    indptr: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    step: wp.array(dtype=wp.float64),
    scale: wp.array(dtype=wp.float64),
):
    """One sweep, row i: step_i = 1 / sqrt(max_j |m_ij|), or 1 where that
    maximum is zero or not finite (a row of NaN stays NaN, for the backward
    error test to refuse); the scaling so far is multiplied by it."""
    i = wp.tid()
    m = wp.float64(0.0)
    for k in range(indptr[i], indptr[i + 1]):
        m = wp.max(m, wp.abs(values[k]))
    t = wp.float64(1.0)
    if wp.isfinite(m) and m > wp.float64(0.0):
        t = wp.float64(1.0) / wp.sqrt(m)
    step[i] = t
    scale[i] = scale[i] * t


@wp.kernel(enable_backward=False)
def _apply_scale(
    rows: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float64),
    values: wp.array(dtype=wp.float64),
):
    """m_ij = s_i m_ij s_j, in place, for the stored entry k (row i =
    rows[k]): one thread per entry, so that neighbouring threads write
    neighbouring values (one thread per row took 1.1 ms against 0.09 ms for
    `_row_scale` on a valve of 2.4 million entries)."""
    k = wp.tid()
    values[k] = values[k] * scale[rows[k]] * scale[indices[k]]


def scale_held(owner, matrix) -> None:
    """Scale the matrix about to be factored, in place, to S M S with
    S = diag(s), and keep s in `owner.scale` (a CuPy array) for the solves:
    x of M x = b is s y, with y of (S M S) y = s b.

    s is built in SCALE_SWEEPS sweeps of a symmetric equilibration in the
    max norm (Ruiz, "A scaling algorithm to equilibrate both rows and
    columns norms in matrices", RAL-TR-2001-034, 2001, here with one scaling
    for rows and columns): each sweep scales row and column i of the
    current matrix by 1 / sqrt of its row's largest entry, and s is the
    product of the sweeps. One sweep makes every row's largest entry 1 only
    where it sits on the diagonal; an unknown scaled by d and coupled to
    others keeps a diagonal near d after one sweep, and the sweeps bring it
    toward 1. Measured (thin-shell tangent, 630 unknowns, matching off): one
    sweep left a coupled unknown scaled by 1e-14 or less, or by 1e12 or
    more, solved wrong; four
    sweeps solved every case from 1e-30 to 1e20, and random scalings of
    each unknown between 1e-10 and 1e10, with the smallest scaled diagonal
    2.9e-4.

    Why: with cuDSS's matching off, a pivot below an absolute threshold
    (near 1e-13, measured) is perturbed, so a regular matrix whose rows are
    small, by its units or by one badly scaled unknown, is solved wrong (a
    tangent times 1e-10 already gave a row-wise error of 1.7e-5, times 1e-14
    573 perturbed pivots of 630). Scaled, the same matrices solve to
    round-off at any scale from 1e-24 to 1e12 (cuDSS
    1.0.0, Quadro RTX 8000). The row-wise backward error is the same for
    (S M S, s b, y) as for (M, b, s y), so `check` tests the scaled system
    the solver holds. With the matching on, cuDSS scales too, and this
    scaling comes first. FEBio leaves Pardiso's own scaling and matching at
    their defaults (NumCore/PardisoSolver.cpp)."""
    import cupy as cp

    t = time.perf_counter()
    n = matrix.shape[0]
    scale = getattr(owner, "scale", None)
    if scale is None or scale.shape[0] != n:
        scale = owner.scale = cp.empty(n, dtype=cp.float64)
        owner._scale_step = cp.empty(n, dtype=cp.float64)
        owner._scale_view = _view(scale, wp.float64, owner.device)
        owner._scale_step_view = _view(owner._scale_step, wp.float64, owner.device)
    scale.fill(1.0)
    views = _views(owner, matrix)
    rows = owner._check_views.get(("rows", id(matrix)))
    if rows is None or rows[0] is not matrix:
        # The row of every stored entry, once per pattern.
        r = cp.repeat(cp.arange(n, dtype=cp.int32), cp.diff(matrix.indptr).astype(cp.int64))
        rows = owner._check_views[("rows", id(matrix))] = (matrix, r, _view(r, wp.int32, owner.device))
    # The values and s were written by CuPy; the launches run on Warp's stream.
    cp.cuda.get_current_stream().synchronize()
    for _ in range(SCALE_SWEEPS):
        wp.launch(
            _row_scale,
            dim=n,
            inputs=[views[1], views[3]],
            outputs=[owner._scale_step_view, owner._scale_view],
            device=owner.device,
            record_tape=False,
        )
        wp.launch(
            _apply_scale,
            dim=matrix.nnz,
            inputs=[rows[2], views[2], owner._scale_step_view],
            outputs=[views[3]],
            device=owner.device,
            record_tape=False,
        )
    # cuDSS factors on CuPy's stream next.
    wp.synchronize_device(owner.device)
    STATS["scalings"] += 1
    STATS["seconds_scale"] += time.perf_counter() - t


def _measure(owner, matrix, X, B, rowwise: bool, tol: float, near: float):
    """One launch of `_backward_error_rows` and one read to the host, with
    the thresholds `tol` and `near`. Returns the host buffer (counts[0:3],
    then maxima; see the kernel) and the largest normwise error over the
    columns, 0 for a column whose residuals are all within UNDERFLOW."""
    n = matrix.shape[0]
    k = 1 if X.ndim == 1 else X.shape[1]
    device = owner.device
    views = _views(owner, matrix)
    out = owner._check_out.get(k)
    if out is None:
        out = owner._check_out[k] = wp.zeros(4 + 4 * k, dtype=wp.float64, device=device)
    else:
        out.zero_()
    x, b = X.ravel(order="F"), B.ravel(order="F")
    # X and B were written by CuPy (cuDSS's solve, the refinement or the
    # Krylov iteration), and the launch below runs on Warp's stream: wait for
    # CuPy's first.
    import cupy as cp

    cp.cuda.get_current_stream().synchronize()
    wp.launch(
        _backward_error_rows,
        dim=(n, k),
        inputs=[n, views[1], views[2], views[3], _view(x, wp.float64, device), _view(b, wp.float64, device)]
        + [wp.float64(tol), wp.float64(near), int(rowwise)],
        outputs=[out[:3], out[3:]],
        device=device,
    )
    host = out.numpy()  # the one read to the host: counts[0:3], then maxima
    normwise = 0.0
    for j in range(k):
        rmax, mmax, xmax, bmax = host[4 + 4 * j : 8 + 4 * j]
        bound = mmax * xmax + bmax
        if not (rmax <= UNDERFLOW):
            normwise = max(normwise, rmax / bound if bound > 0.0 else float("inf"))
    return host, normwise


def check(owner, matrix, X, B, rowwise: bool = True, refine: bool = True) -> float:
    """The backward error test of a solution X of `matrix` X = B (`ROWWISE_TOL`).

    A finite X with a row above NEAR_TOL (failing, or a near miss) is
    refined once in place on the factors `owner.solver` holds,
    X += M^-1 (B - M X), all columns at once, and tested again (the
    substitution of the refinement is not itself tested). A non-finite X is
    not refined.

    The thresholds are the solver's, where it has them (`owner.rowwise_tol`,
    `owner.near_tol`, and `owner.guard_refines`, False for FP32 factors,
    which the test does not refine; `guard_thresholds`), and the module's
    otherwise.

    Args:
        owner: The solver object (CudssSolver or cudss_reuse.PaddedCudssSolver);
            it keeps the Warp views of the matrix and the output buffers.
        matrix: The CuPy CSR matrix (int32 indices) that X is tested against:
            for a direct back-solve the one whose factors the solver holds.
        X, B: CuPy arrays of shape (n,) or (n, k), column-major. X may be
            changed in place by the refinement.
        rowwise: False tests only that every residual and bound is finite
            (the caller then tests the returned normwise error itself), and
            does not refine.
        refine: False tests X as it is, without the refinement (for tests
            of the threshold itself).

    Returns:
        The largest normwise error ||M x - b|| / (||M|| ||x|| + ||b||) over
        the columns of the X accepted (infinity norms; 0 where the residual is
        within UNDERFLOW).

    Raises CudssNumericalError when a row fails (after the refinement, for a
    finite X). One launch over (row, column) and one read to the host, and
    two of each and a substitution where X is refined: the read a back-solve
    already made to test the solution for finiteness, which this replaces.
    """
    t = time.perf_counter()
    n = matrix.shape[0]
    k = 1 if X.ndim == 1 else X.shape[1]
    tol = getattr(owner, "rowwise_tol", ROWWISE_TOL)
    near = getattr(owner, "near_tol", NEAR_TOL)
    refine = refine and getattr(owner, "guard_refines", True)
    host, normwise = _measure(owner, matrix, X, B, rowwise, tol, near)
    refined = False
    if (host[0] > 0 or host[1] > 0) and rowwise and refine and host[2] == 0:
        # Finite, and failing or a near miss: one step of iterative
        # refinement, as Pardiso's in FEBio (ROWWISE_TOL, NEAR_TOL).
        import cupy as cp

        before = float(host[3])
        R = cp.asfortranarray((B - matrix @ X).reshape(n, k, order="F"))
        DX = substitute_columns(owner, R)
        X += DX.reshape(X.shape, order="F")
        STATS["refined_solves"] += 1
        STATS["refined_columns"] += k
        STATS["refined_rowwise_max"] = max(STATS["refined_rowwise_max"], before)
        refined = True
        host, normwise = _measure(owner, matrix, X, B, rowwise, tol, near)
    STATS["checked_columns"] += k
    if host[0] == 0:
        if rowwise:  # of the direct solves only; a Krylov solution is held normwise
            STATS["near_misses"] += int(host[1])
            STATS["rowwise_max"] = max(STATS["rowwise_max"], float(host[3]))
        if normwise == normwise:  # not NaN
            STATS["normwise_max"] = max(STATS["normwise_max"], normwise)
    STATS["seconds_check"] += time.perf_counter() - t
    if host[0] > 0:
        STATS["check_failures"] += 1
        raise CudssNumericalError(
            f"cuDSS's solution fails the backward error test in {int(host[0])} of {n * k} rows"
            + (" after one step of refinement" if refined else "")
            + f", {int(host[2])} of them not finite (largest finite row-wise error {host[3]:.3g}, "
            f"limit {tol:g})"
            if rowwise
            else f"the solution is not finite in {int(host[2])} of {n * k} rows"
        )
    return normwise


def count_pivots(solver) -> None:
    """After a factorization: cuDSS's count of perturbed pivots (npivots).
    Above zero it is counted and warned of, and does not raise: whether the
    solution is used is the backward error test's to say (`check`). Measured
    (cuDSS 1.0.0): factorizations with one perturbed pivot gave
    solutions with row-wise errors of 2e-16; those with three, on matrices
    with zero rows, failed the test. A factorization of a solver made
    with a pivoting other than "AUTO" ("NONE" or another) is counted as
    well (STATS["unpivoted_factorizations"]: not AUTO)."""
    if getattr(solver, "pinned", {}).get("pivot", "AUTO") != "AUTO":
        STATS["unpivoted_factorizations"] += 1
    npivots = int(solver.factorization_info.npivots)
    if npivots > 0:
        STATS["perturbed_factorizations"] += 1
        STATS["npivots_max"] = max(STATS["npivots_max"], npivots)
        warnings.warn(
            f"cuDSS perturbed {npivots} pivot(s) in a factorization; its solutions are kept only if they pass "
            "the backward error test",
            CudssPivotWarning,
            stacklevel=3,
        )


def _pinned_values(pinned: dict) -> dict:
    """The cuDSS settings, by name of ConfigParam, of a solver made with
    `pinned` (what `make_solver` records): SETTINGS, the matching, the
    pivoting, the pivot epsilon of the precision, and the overrides."""
    bindings = _cudss_backend._bindings()
    names = [m.name for m in bindings.MatchingAlg]
    if pinned["matching"] not in names:
        raise ValueError(f"cudss.MATCHING is {pinned['matching']!r}; it is one of {', '.join(names)}")
    check_pivot(pinned["pivot"], "the pivoting (cudss.PIVOT or the run's)")
    values = dict(SETTINGS, MATCHING_ALG=int(bindings.MatchingAlg[pinned["matching"]]))
    values["PIVOT_TYPE"] = int(bindings.PivotType["PIVOT_" + pinned["pivot"]])
    if pinned["precision"] == "float32":
        values["PIVOT_EPSILON"] = PIVOT_EPSILON_FP32
    if pinned["reordering"] is not None:
        values["REORDERING_ALG"] = int(bindings.ReorderingAlg[pinned["reordering"]])
    if pinned["host_threads"] is not None:
        values["HOST_NTHREADS"] = pinned["host_threads"]
    if pinned["deterministic"]:
        values["DETERMINISTIC_MODE"] = 1
    if pinned.get("nd_nlevels") is not None:
        values["ND_NLEVELS"] = pinned["nd_nlevels"]
    return values


def pin_settings(
    solver, reordering: str | None = None, host_threads: int | None = None, precision: str = "float64"
) -> dict:
    """Set every cuDSS setting of an nvmath DirectSolver (SETTINGS, the
    matching MATCHING, the pivoting in force `pivot_in_force`, the
    deterministic mode with DETERMINISTIC, the levels of the dissection
    where a run gives them, `nd_nlevels_in_force`), before
    its analysis. `reordering` (a name of ReorderingAlg) and `host_threads`
    replace the reordering and cuDSS's host threads where given
    (cudss_reuse.REORDERING, HOST_THREADS). `precision` is that of the
    factors: "float32" pins the pivot epsilon at PIVOT_EPSILON_FP32. Called
    by `make_solver`; returns what was asked, as `make_solver` records it."""
    pinned = dict(
        matching=MATCHING,
        pivot=pivot_in_force(),
        deterministic=DETERMINISTIC,
        reordering=reordering,
        host_threads=host_threads,
        precision=precision,
        nd_nlevels=nd_nlevels_in_force(),
    )
    for name, value in _pinned_values(pinned).items():
        _cudss_backend.set_config(solver, name, value)
    return pinned


def make_solver(
    matrix, rhs, *, symmetric: bool = False, reordering: str | None = None, host_threads: int | None = None
):
    """A new nvmath-python DirectSolver for the CuPy CSR `matrix` and
    right-hand side `rhs`, with every setting pinned (`pin_settings`), not
    yet analysed. The one place in this package that calls nvmath-python's
    constructor; a package built on this one makes its cuDSS solvers here as
    well (docs/design/linear_solve.md, "Rules for every cuDSS solver").

    The precision is that of `matrix` (float64 or float32; `rhs` has the
    same). `symmetric` makes the symmetric indefinite type (LDL^T,
    SYMMETRIC, the LOWER view: cuDSS reads the lower triangle of the full
    matrix given); GENERAL (LU) otherwise. What was pinned is kept on the
    solver (`solver.pinned`, with the type) for `assert_pinned`."""
    _, _, nsa = _modules()
    precision = str(matrix.dtype)
    if precision not in FACTOR_DTYPES or str(rhs.dtype) != precision:
        raise ValueError(
            f"make_solver takes a float64 or float32 matrix and a right-hand side of the same type, "
            f"not {matrix.dtype} and {rhs.dtype}"
        )
    if symmetric:
        kind = dict(
            sparse_system_type=nsa.DirectSolverMatrixType.SYMMETRIC,
            sparse_system_view=nsa.DirectSolverMatrixViewType.LOWER,
        )
    else:
        kind = dict(sparse_system_type=nsa.DirectSolverMatrixType.GENERAL)
    options = nsa.DirectSolverOptions(**kind, blocking=True, multithreading_lib=_threading_layer())
    solver = nsa.DirectSolver(matrix, rhs, options=options, execution=nsa.ExecutionCUDA())
    try:
        pinned = pin_settings(solver, reordering, host_threads, precision)
    except BaseException:
        solver.free()
        raise
    solver.pinned = dict(pinned, symmetric=symmetric)
    return solver


def expected_config(solver) -> dict:
    """The whole configuration a solver made by `make_solver` must read back
    (_cudss_backend.read_config): READ_BACK, with what `pin_settings` set
    from SETTINGS, the matching, the precision and the overrides the solver
    was made with (`solver.pinned`). The type (GENERAL or SYMMETRIC) changes
    no parameter: both read back the same (cuDSS 1.0.0)."""
    return dict(READ_BACK, **_pinned_values(solver.pinned))


def assert_pinned(solver) -> None:
    """Raise AssertionError unless the cuDSS configuration of `solver` (made
    by `make_solver`, and factored, so that cuDSS has resolved its values)
    reads back `expected_config(solver)`: the same parameters, integers
    exactly and floats to a relative 1e-12. For the read-back test of every
    class of cuDSS solver, in this package or one built on it."""
    import math

    if getattr(solver, "pinned", None) is None:
        raise AssertionError("the solver was not made by cudss.make_solver: its settings were not pinned")
    got, want = _cudss_backend.read_config(solver), expected_config(solver)
    wrong = []
    if sorted(got) != sorted(want):
        wrong.append(f"parameters {sorted(set(got) ^ set(want))} are not in both the read-back and the table")
    for name, value in want.items():
        if name not in got:
            continue
        if isinstance(value, float):
            ok = math.isclose(got[name], value, rel_tol=1e-12, abs_tol=0.0)
        else:
            ok = got[name] == value
        if not ok:
            wrong.append(f"{name} reads {got[name]!r}, expected {value!r}")
    if wrong:
        raise AssertionError("cuDSS settings not as pinned: " + "; ".join(wrong))


def _to_factor_dtype(owner, B):
    """B (FP64, CuPy) in the precision of the solver's factors, column-major."""
    import cupy as cp

    dtype = cp.dtype(getattr(owner, "factor_dtype", "float64"))
    return cp.asfortranarray(B if B.dtype == dtype else B.astype(dtype))


def substitute_columns(owner, B):
    """M^-1 B on the factors `owner.solver` holds, B a CuPy (n, k) FP64
    array: cast to the precision of the factors, one call of cuDSS's solve
    phase (_cudss_backend.solve_columns), and the result in FP64. Not
    tested (`check` is)."""
    import cupy as cp

    X = _cudss_backend.solve_columns(owner.solver, _to_factor_dtype(owner, B))
    return X if X.dtype == cp.float64 else X.astype(cp.float64, order="F")


def _substitute_one(owner, b):
    """M^-1 b for one FP64 vector b, through the right-hand side the solver
    was made with (`owner.rhs`, in the precision of the factors): a new FP64
    array."""
    import cupy as cp

    owner.rhs[...] = b
    y = owner.solver.solve()
    return y.astype(cp.float64) if y.dtype != cp.float64 else y


def solve_held(owner, b):
    """y with M y = b, M = `owner.held()` the FP64 matrix whose factors the
    solver holds, b one FP64 vector (CuPy, not the solver's own right-hand
    side): the substitution, `owner.refine` steps of refinement with the
    residual in FP64 (a warning where the last contracts the residual by
    less than CONTRACTION_TOL), and the backward error test (`check`). The
    direct back-solve of every class of this package. With refine="auto"
    and FP32 factors, `_refine_auto` refines, and a stall falls back to
    FP64 factors (`FactorOptions._fall_back`); with refine="stagnation",
    `_solve_stagnation`."""
    if _stagnation(owner):
        return _solve_stagnation(owner, b)
    if _auto(owner):
        try:
            y = _refine_auto(owner, b, _substitute_one(owner, b), lambda r: _substitute_one(owner, r))
        except _Stall as stall:
            owner._fall_back(str(stall))
            y = _substitute_one(owner, b)
        check(owner, owner.held(), y, b)
        return y
    y = _substitute_one(owner, b)
    refine = _fixed_steps(owner)
    if refine:
        r = b - owner.held() @ y
        for _ in range(refine):
            before = r
            y = y + _substitute_one(owner, r)
            r = b - owner.held() @ y
        _contraction(owner, before, r, b, refuse=False)
    check(owner, owner.held(), y, b)
    return y


def _auto(owner) -> bool:
    """refine="auto" on FP32 factors: what `_refine_auto` refines."""
    return getattr(owner, "refine", 0) == "auto" and getattr(owner, "factor_dtype", "float64") == "float32"


def _stagnation(owner) -> bool:
    """refine="stagnation" on FP32 factors: what `_solve_stagnation` solves."""
    return getattr(owner, "refine", 0) == "stagnation" and getattr(owner, "factor_dtype", "float64") == "float32"


class Refinement(NamedTuple):
    """What `refine_to_stagnation` returns.

    Attributes:
        x: The solution kept: the last iterate, unless a step made both
            measures worse, which is dropped.
        steps: The steps of refinement taken.
        kind: None; "contraction", a first step that contracted the
            residual by less than the stall ratio, or a value that is not
            finite (the caller redoes the solve on FP64 factors); or
            "residual", ||b - M x||_2 / ||b||_2 above the acceptance when the
            refinement stopped (kept, for the backward error test to judge).
        contraction: ||r_1||_2 / ||r_0||_2 of the first step (0 without a
            step, infinity where the first solution is not finite).
        residual: ||b - M x||_2 / ||b||_2 of x.
        rowwise: The row-wise backward error of x.
        capped: The refinement stopped at the most steps, still above its floors.
    """

    x: object
    steps: int
    kind: str | None
    contraction: float
    residual: float
    rowwise: float
    capped: bool


def _frobenius(M, xp) -> float:
    """||M||_F of a sparse (SciPy or CuPy) or dense matrix."""
    data = M.data if hasattr(M, "nnz") else M
    return float(xp.sqrt((xp.abs(data) ** 2).sum()))


def refine_to_stagnation(
    solve,
    M,
    absM,
    b,
    xp,
    stall: float | None = None,
    most: int | None = None,
    accept: float | None = None,
    near: float | None = None,
) -> Refinement:
    """x of M x = b by `solve`, an approximate M^-1 (FP32 factors), refined
    in FP64 until the row-wise backward error stops improving (STAGNATION_STALL
    and the constants after it say the rule).

    Each step solves for the residual scaled to unit norm, x += rho
    solve(r / rho), so that a small residual keeps its digits in the
    factors' precision.

    Args:
        solve: r -> approximate M^-1 r, FP64 in and out.
        M: The FP64 matrix (sparse, SciPy or CuPy, or dense).
        absM: |M|, entry by entry, of the same kind.
        b: The right-hand side, one FP64 vector.
        xp: NumPy or CuPy, the module of the arrays.
        stall, most, accept, near: STAGNATION_STALL, STAGNATION_MAX_STEPS,
            STAGNATION_ACCEPT and NEAR_TOL where not given.

    Returns:
        A Refinement.
    """
    stall = STAGNATION_STALL if stall is None else stall
    most = STAGNATION_MAX_STEPS if most is None else most
    accept = STAGNATION_ACCEPT if accept is None else accept
    near = NEAR_TOL if near is None else near

    def norm(v):
        return float(xp.linalg.norm(v))

    def rowwise(r, x):
        # A row whose bound is zero (a zero row of M with b_i = 0) counts |r_i|.
        d = absM @ xp.abs(x) + xp.abs(b)
        return float(xp.max(xp.abs(r) / xp.where(d > 0, d, 1.0)))

    nb = norm(b)
    x = solve(b)
    if nb == 0.0:
        return Refinement(x, 0, None, 0.0, 0.0, 0.0, False)
    r = b - M @ x
    rho, rw = norm(r), rowwise(r, x)
    if not (math.isfinite(rho) and math.isfinite(rw)):
        return Refinement(x, 0, "contraction", math.inf, math.inf, math.inf, False)
    scale = _frobenius(M, xp)

    def floor(v):
        # Unit round-off of the normwise backward error: no step goes below it.
        return EPS64 * (scale * norm(v) + nb)

    steps, contraction, capped = 0, 0.0, False
    while rho > floor(x) or rw > near:
        if steps == most:
            capped = True
            break
        x_new = x + rho * solve(r / rho)
        steps += 1
        r_new = b - M @ x_new
        rho_new, rw_new = norm(r_new), rowwise(r_new, x_new)
        if steps == 1:
            contraction = rho_new / rho
            if not (math.isfinite(rho_new) and (contraction <= stall or rho_new <= floor(x_new))):
                return Refinement(x, steps, "contraction", contraction, rho / nb, rw, False)
        if not (math.isfinite(rho_new) and math.isfinite(rw_new)):
            break  # the last finite iterate is kept
        if rho_new > rho and rw_new > rw:
            break  # worse by both measures: not kept
        halved = rho_new <= 0.5 * rho or rw_new <= 0.5 * rw
        x, r, rho, rw = x_new, r_new, rho_new, rw_new
        if not halved:
            break
    kind = None if rho / nb <= accept else "residual"
    return Refinement(x, steps, kind, contraction, rho / nb, rw, capped)


def _abs_held(owner, M):
    """|M| of the held matrix M, entry by entry, on its pattern: kept on
    `owner` and its values renewed once per factorization (`generation`)."""
    import cupyx.scipy.sparse as csp

    kept = getattr(owner, "_abs_matrix", None)
    generation = getattr(owner, "generation", None)
    if kept is not None and kept[0] is M:
        if kept[1] != generation:
            kept[2].data[...] = owner.cp.abs(M.data)
            owner._abs_matrix = (M, generation, kept[2])
        return kept[2]
    absM = csp.csr_matrix((owner.cp.abs(M.data), M.indices, M.indptr), shape=M.shape)
    owner._abs_matrix = (M, generation, absM)
    return absM


def _redo_fp64(owner, M, b):
    """y of M y = b, M the scaled FP64 matrix `owner.held()`, on FP64
    factors of M made for this solve only: a new solver (`make_solver`, with
    the type, reordering and host threads of the one at hand), analysed,
    factored, solved once and freed. The FP32 factors of `owner` stay for
    the next solve."""
    t = time.perf_counter()
    cp = owner.cp
    rhs = cp.zeros(M.shape[0], dtype=cp.float64)
    reordering, host_threads = getattr(owner, "_solver_args", (None, None))
    solver = make_solver(M, rhs, symmetric=owner.symmetric, reordering=reordering, host_threads=host_threads)
    try:
        solver.plan()
        solver.factorize()
        cp.cuda.Stream.null.synchronize()
        count_pivots(solver)
        rhs[...] = b
        y = solver.solve().copy()
        cp.cuda.Stream.null.synchronize()
    finally:
        solver.free()
    seconds = time.perf_counter() - t
    STATS["stagnation_redo_factorizations"] += 1
    STATS["stagnation_seconds_redo"] += seconds
    record = run_refinement()
    record["seconds_stagnation_redo"] += seconds
    record["stagnation_attempt_redos"] += 1
    return y


def _solve_stagnation(owner, b):
    """y with M y = b on the FP32 factors of `owner` (refine="stagnation"):
    `refine_to_stagnation`, counted in STATS and the run's record
    (`run_refinement`). A "contraction" stall is redone on FP64 factors
    (`_redo_fp64`) and tested without the test's own refinement, which
    would run on the FP32 factors that stalled; a "residual" stall is kept
    and tested as any solve. The test has FP64's thresholds
    (`guard_thresholds`)."""
    M = owner.held()
    out = refine_to_stagnation(lambda r: _substitute_one(owner, r), M, _abs_held(owner, M), b, owner.cp)
    record = run_refinement()
    STATS["stagnation_solves"] += 1
    STATS["stagnation_steps"] += out.steps
    STATS["stagnation_steps_max"] = max(STATS["stagnation_steps_max"], out.steps)
    record["stagnation_steps"][out.steps] += 1
    if out.capped:
        STATS["stagnation_capped"] += 1
        record["stagnation_capped"] += 1
    if out.kind == "contraction":
        STATS["stagnation_contraction_stalls"] += 1
        record["stagnation_contraction_stalls"] += 1
        record["stagnation_attempt_stalls"] += 1
        y = _redo_fp64(owner, M, b)
        check(owner, M, y, b, refine=False)
        return y
    if out.kind == "residual":
        STATS["stagnation_residual_stalls"] += 1
        record["stagnation_residual_stalls"] += 1
    check(owner, M, out.x, b)
    return out.x


def attempt_failed(reason: str, last_retry: bool = False) -> bool:
    """A time step attempt of the run in progress failed (analysis/steps.py,
    before its retry). With refine="stagnation" on FP32 factors, the failed
    attempt is counted, and once `stagnation_fp64_after_in_force` (the
    run's `stagnation_fp64_after`, else STAGNATION_FP64_AFTER) attempts of the time
    step have failed, or where the retry about to be made is the last the
    time stepper allows (`last_retry`), the retries of that time step solve
    on FP64 factors: the run's record says so ("stagnation_fp64_step"), so
    that every cuDSS solver the run makes until the step converges factors
    in FP64 (`FactorOptions`), and `step_converged` returns the run to FP32
    factors. Newton's iterates on refined FP32 solves can leave FP64's path
    on a hard step, where FP64's retries recover; a step that fails once
    and converges on its FP32 retry keeps the run's FP32 solvers. Counted
    (STATS "stagnation_attempt_fallbacks", once per time step; each failed
    attempt's contraction stalls and redos) and warned of once per run
    (CudssFallbackWarning). Returns True where this call moved the step to
    FP64: the caller then drops the run's kept FP32 solvers
    (warp_linear.cudss_attempt_failed). Nothing for any other setting:
    "auto" falls back for the rest of the run, after a stall only
    (`FactorOptions._fall_back`)."""
    run = _RUN.get()
    if run is None or run.refine != "stagnation" or run.factor_dtype != "float32":
        return False
    record = run.refinement
    record["stagnation_failed_attempts"] += 1
    STATS["stagnation_failed_attempts_total"] += 1
    STATS["stagnation_attempt_contraction_stalls"].append(record["stagnation_attempt_stalls"])
    STATS["stagnation_attempt_redos"].append(record["stagnation_attempt_redos"])
    record["stagnation_attempt_stalls"] = record["stagnation_attempt_redos"] = 0
    if record["stagnation_fp64_step"]:
        return False
    if record["stagnation_failed_attempts"] < stagnation_fp64_after_in_force() and not last_retry:
        return False
    record["stagnation_fp64_step"] = True
    record["stagnation_fp64_steps"] += 1
    STATS["stagnation_attempt_fallbacks"] += 1
    if not record["stagnation_said"]:
        record["stagnation_said"] = True
        warnings.warn(
            f'refine "stagnation": attempt {record["stagnation_failed_attempts"]} of a time step failed ({reason}); '
            "its retries solve on FP64 factors, and the run returns to FP32 factors once the step converges",
            CudssFallbackWarning,
            stacklevel=3,
        )
    return True


def step_converged() -> bool:
    """A time step of the run in progress converged (analysis/steps.py): its
    count of failed attempts (`attempt_failed`) starts again from 0.
    Returns True where its retries were on FP64 factors, and ends that: the
    solvers the run makes from here on factor in FP32 again; the caller
    drops the FP64 ones it kept (warp_linear.cudss_step_converged)."""
    run = _RUN.get()
    if run is None:
        return False
    record = run.refinement
    record["stagnation_failed_attempts"] = 0
    record["stagnation_attempt_stalls"] = record["stagnation_attempt_redos"] = 0
    if not record["stagnation_fp64_step"]:
        return False
    record["stagnation_fp64_step"] = False
    return True


def _fixed_steps(owner) -> int:
    """The fixed steps of refinement of `owner`: its `refine`, and none for
    "auto" on FP64 factors (after a fallback), whose solve is FP64's."""
    refine = getattr(owner, "refine", 0)
    return refine if isinstance(refine, int) else 0


def _delta(D, Y) -> float:
    """max over columns of ||D_j||_inf / ||Y_j||_inf (one read to the host);
    NaN where a column of D or Y is not finite, so that `_refine_auto` does
    not take it for a converged one (0/0 is 0, d/0 infinity)."""
    import cupy as cp

    d = cp.abs(D).max(axis=0)
    y = cp.abs(Y).max(axis=0)
    ratio = cp.where(y > 0, d / cp.where(y > 0, y, 1.0), cp.where(d > 0, cp.inf, 0.0))
    finite = cp.isfinite(D).all(axis=0) & cp.isfinite(Y).all(axis=0)
    return float(cp.where(finite, ratio, cp.nan).max())


def _refine_auto(owner, B, Y, substitute):
    """Y, the substitution on FP32 factors of `owner` for M Y = B (M =
    `owner.held()`, B a vector or columns), refined until the forward error
    estimate est_k = delta_k q / (1 - q) is within AUTO_TOL after at least
    AUTO_MIN_STEPS steps (AUTO_TOL, the step ratio, STEP_FLOOR). `substitute`
    is M^-1 on the factors, FP64 in and out. Raises _Stall on a correction
    or solution that is not finite, above STEP_RATIO_STALL, after
    AUTO_MAX_STEPS steps above AUTO_TOL, or at once where the run has
    already fallen back; a solve accepted goes into STATS and the run's
    record (`run_refinement`)."""
    record = run_refinement()
    if record["fallen_back"]:
        raise _Stall("the run has fallen back to FP64 factors")
    M = owner.held()
    prev, ratio, est, k = 1.0, 0.0, float("inf"), 0
    for k in range(1, AUTO_MAX_STEPS + 1):
        D = substitute(B - M @ Y)
        Y = Y + D
        delta = _delta(D, Y)
        if not math.isfinite(delta):
            raise _Stall(f"the refinement is not finite at step {k}")
        if delta <= STEP_FLOOR:
            est = delta
            break
        ratio = max(ratio, delta / prev)
        prev = delta
        if ratio > STEP_RATIO_STALL:
            raise _Stall(f"the step ratio of the refinement is {ratio:.2g} at step {k}, above {STEP_RATIO_STALL}")
        est = delta * ratio / (1.0 - ratio)
        if est <= AUTO_TOL and k >= AUTO_MIN_STEPS:
            break
    else:
        raise _Stall(f"the forward error estimate is {est:.2g} after {k} steps, above {AUTO_TOL:g}")
    STATS["auto_solves"] += 1
    STATS["auto_steps"] += k
    STATS["auto_steps_max"] = max(STATS["auto_steps_max"], k)
    STATS["step_ratio_max"] = max(STATS["step_ratio_max"], ratio)
    record["auto_steps"][k] += 1
    record["step_ratio_max"] = max(record["step_ratio_max"], ratio)
    return Y


def _contraction(owner, before, after, b, refuse: bool) -> None:
    """With FP32 factors, the contraction of the last step of refinement,
    column by column, ||after||_inf / ||before||_inf, over the columns whose
    `before` is above CONTRACTION_FLOOR times the largest entry of their
    right-hand side `b` (0 if none is), into STATS and the run's record
    (`run_refinement`); above
    CONTRACTION_TOL: refused where `refuse`, else a warning once per run
    and a count. Nothing with FP64 factors, whose refinement starts at
    round-off."""
    import cupy as cp

    if getattr(owner, "factor_dtype", "float64") != "float32":
        return
    top = cp.abs(after).max(axis=0)
    bottom = cp.abs(before).max(axis=0)
    above = bottom > CONTRACTION_FLOOR * cp.abs(b).max(axis=0)
    rho = float(cp.max(cp.where(above, top / cp.where(above, bottom, 1.0), 0.0)))
    STATS["contraction_max"] = max(STATS["contraction_max"], rho)
    record = run_refinement()
    record["contraction_max"] = max(record["contraction_max"], rho)
    if not rho > CONTRACTION_TOL:
        return
    if refuse:
        raise CudssNumericalError(
            f"refinement on {owner.factor_dtype} factors contracted the residual by {rho:.2g} in its last step, "
            f"above {CONTRACTION_TOL}: the factors are too far from the matrix for these right-hand sides"
        )
    STATS["slow_refinements"] += 1
    record["slow_refinements"] += 1
    if not record["said"]:
        record["said"] = True
        warnings.warn(
            f"refinement on {owner.factor_dtype} factors contracted the residual by only {rho:.2g} "
            f"(above {CONTRACTION_TOL}): the solution passed the backward error test, but its forward error "
            "may be large; Newton's FP64 residual keeps the run on its equations, and a result to report is "
            "made with FP64 factors",
            CudssRefinementWarning,
            stacklevel=3,
        )


def solve_columns(owner, rows_in, rows_out, chunk: int = 0) -> None:
    """rows_out[j] = A^-1 rows_in[j] for every row j, on the factors the
    solver object `owner` holds (its nvmath DirectSolver `owner.solver`, and
    `owner.held()`, the matrix those factors are of): CuPy arrays (k, m), one
    right-hand side per row. At most `chunk` columns per call of cuDSS (0:
    all k in one), and one at a time in the deterministic mode, which takes
    one right-hand side only. Every call's columns are refined as
    `solve_held` refines (`owner.refine`), are refused where the last step
    contracts the residual by less than CONTRACTION_TOL (with refine="auto",
    refined and falling back as `solve_held`, the worst column deciding), and pass the backward error test
    (`check`), on the scaled system the solver holds (`scale_held`).
    Shared by CudssSolver and cudss_reuse.PaddedCudssSolver."""
    import cupy as cp

    global _said_one_column  # noqa: PLW0603
    k = rows_in.shape[0]
    if DETERMINISTIC:
        chunk = 1
        if not _said_one_column and k > 1:
            _said_one_column = True
            warnings.warn(
                "cuDSS's deterministic mode takes one right-hand side at a time: back_solve_many solves "
                f"its {k} right-hand sides one after the other",
                stacklevel=3,
            )
    chunk = chunk or k
    for start in range(0, k, chunk):
        stop = min(start + chunk, k)
        # The solver holds S M S (`scale_held`): Y of (S M S) Y = S B, X = S Y.
        B = cp.asfortranarray(rows_in[start:stop].T * owner.scale[:, None])
        if _auto(owner):
            try:
                Y = _refine_auto(
                    owner,
                    B,
                    substitute_columns(owner, B),
                    lambda R: substitute_columns(owner, cp.asfortranarray(R)),
                )
            except _Stall as stall:
                owner._fall_back(str(stall))
                Y = substitute_columns(owner, B)
            check(owner, owner.held(), Y, B)
            rows_out[start:stop] = (Y * owner.scale[:, None]).T
            continue
        Y = substitute_columns(owner, B)
        refine = _fixed_steps(owner)
        if refine:
            R = B - owner.held() @ Y
            for _ in range(refine):
                before = R
                Y += substitute_columns(owner, cp.asfortranarray(R))
                R = B - owner.held() @ Y
            # Several right-hand sides have no Newton iteration after them.
            _contraction(owner, before, R, B, refuse=True)
        check(owner, owner.held(), Y, B)
        rows_out[start:stop] = (Y * owner.scale[:, None]).T


def check_symmetry(owner, matrix, force: bool = False) -> None:
    """For a solver of the symmetric type (`owner.symmetric`): refuse a
    `matrix` (CuPy CSR, FP64) whose ||M - M^T||_F / ||M||_F exceeds
    SYMMETRY_TOL (ValueError), at the first call, whenever `force` is given
    (at every analysis, and before several right-hand sides), and at every
    SYMMETRY_EVERY-th factorization after the last check. The other calls
    only count; a forced check is not counted, so the factorization that
    follows an analysis is the first of the next SYMMETRY_EVERY. Nothing
    for GENERAL."""
    if not getattr(owner, "symmetric", False):
        return
    if force:
        owner._since_symmetry = 0
    else:
        owner._since_symmetry = getattr(owner, "_since_symmetry", SYMMETRY_EVERY) + 1
        if owner._since_symmetry <= SYMMETRY_EVERY:
            return
        owner._since_symmetry = 1
    cp = owner.cp
    norm = float(cp.sqrt((matrix.data**2).sum()))
    difference = (matrix - matrix.T).tocsr()
    asymmetry = float(cp.sqrt((difference.data**2).sum())) / norm if norm > 0.0 else 0.0
    if not asymmetry <= SYMMETRY_TOL:
        raise ValueError(
            f"a cuDSS solver of the symmetric type was given a matrix with ||M - M^T|| / ||M|| = {asymmetry:.3g} "
            f"(above {SYMMETRY_TOL:g}); use the general type (symmetric=False, a run's default)"
        )


def discard(solver, solvers: dict | None = None) -> None:
    """Drop `solver` from the cache that keeps it and free it: what is done
    with a solver whose factorization or solve has failed, so that the next
    call makes a new one with an analysis of its own. The cache is
    `solvers` where given, and otherwise the solver's own registry
    (`solver.registry`, set by whoever keeps it: this module's `solver_for`,
    cudss_reuse.py's, or a package built on them); a solver no cache keeps
    is only freed.

    With the matching on (AUTO; MATCHING) cuDSS's analysis reads the values
    of the matrix it is made with, not only its pattern. A solver analysed on
    a singular matrix was measured to return a non-finite solution for every
    later regular matrix of the same pattern, while a new solver solved that
    matrix to round-off (`ch_truss_rest_length` with every chord slack, then
    with its chords taut; tests/test_cudss_failure.py). So a failure is not
    left in the cache to be met again by the next model or by the retry of
    the time step. Factors handed out from the solver are refused after
    this (generation -1)."""
    if solvers is None:
        solvers = getattr(solver, "registry", None) or {}
    for key, kept in list(solvers.items()):
        if kept is solver:
            del solvers[key]
    solver.generation = -1
    solver.close()


@contextlib.contextmanager
def discarded_on_failure(solver, solvers: dict | None = None):
    """Run the block; if it raises, `discard` the solver (from `solvers`, or
    its own registry) and pass the error on."""
    try:
        yield
    except Exception:
        discard(solver, solvers)
        raise


class CudssUnavailable(RuntimeError):
    """cuDSS cannot be used here: not installed, or not a CUDA device."""


class CudssNumericalError(RuntimeError):
    """cuDSS ran and did not produce a usable solution."""


def _modules():
    try:
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import nvmath.sparse.advanced as nsa
    except ImportError as err:
        from .warp_linear import INSTALL_CUDSS

        raise CudssUnavailable(
            'the "cudss" linear solver needs nvmath-python and CuPy, which are not installed: ' + INSTALL_CUDSS
        ) from err
    return cp, csp, nsa


def check_installed() -> None:
    """Raise CudssUnavailable if nvmath-python or CuPy is not installed.
    Looks for the packages without importing them, so it costs nothing
    before a model is built (warp_linear.check_available)."""
    import importlib.util

    if importlib.util.find_spec("nvmath") is None or importlib.util.find_spec("cupy") is None:
        _modules()


def _threading_layer():
    """Path of cuDSS's OpenMP threading layer, which its wheel ships, or None.
    cuDSS uses it for the host part of the analysis (reordering); without it
    that part runs on one thread and nvmath warns at every analysis. Looked
    for beside nvmath-python (the site-packages it is installed in, a venv
    or not), then under the interpreter's prefix."""
    import glob
    import os
    import sys

    import nvmath

    pattern = os.path.join("nvidia", "cu*", "lib", "libcudss_mtlayer_gomp.so*")
    site = os.path.dirname(os.path.dirname(nvmath.__file__))
    found = sorted(glob.glob(os.path.join(site, pattern)))
    if not found:
        found = sorted(glob.glob(os.path.join(sys.prefix, "lib", "python3*", "site-packages", pattern)))
    return found[0] if found else None


def _csr_pattern(cp, A):
    """Scalar CSR index arrays of a BSR matrix with 3x3 blocks, and the map
    that gathers its value buffer into CSR order. All on the device."""
    n = A.nrow
    nnz = A.nnz_sync()
    off = cp.asarray(A.offsets)[: n + 1].astype(cp.int64)
    col = cp.asarray(A.columns)[:nnz]
    per_row = off[1:] - off[:-1]
    block_row = cp.repeat(cp.arange(n, dtype=cp.int64), per_row.get().tolist())
    local = cp.arange(nnz, dtype=cp.int64) - off[block_row]
    i = cp.arange(3, dtype=cp.int64)
    # Entry (block k, row i, column j) goes to
    # 9 off[r] + i * 3 * blocks_in_row[r] + 3 * local + j.
    dest = (
        (9 * off[block_row])[:, None, None]
        + i[None, :, None] * 3 * per_row[block_row][:, None, None]
        + 3 * local[:, None, None]
        + i[None, None, :]
    ).reshape(-1)
    gather = cp.empty(9 * nnz, dtype=cp.int64)
    gather[dest] = cp.arange(9 * nnz, dtype=cp.int64)
    indices = cp.empty(9 * nnz, dtype=cp.int32)
    columns = 3 * col[:, None, None] + cp.arange(3, dtype=cp.int32)[None, None, :] + cp.zeros((1, 3, 1), cp.int32)
    indices[dest] = columns.reshape(-1).astype(cp.int32)
    indptr = cp.zeros(3 * n + 1, dtype=cp.int32)
    indptr[1:] = cp.cumsum(cp.repeat(3 * per_row, 3)).astype(cp.int32)
    return indptr, indices, gather, nnz


class FactorOptions:
    """The options every cuDSS solver class of this package shares, and the
    steps of its sequence that depend on them: the type (`symmetric`), the
    precision of the factors (`factor_dtype`) and the refinement
    (`refine`), with the thresholds of the backward error test they imply
    (`guard_thresholds`) and the registry that keeps the solver (`discard`).

    The sequence, in the classes: make the solver (`_make_solver`, through
    `make_solver`); before each analysis and factorization, write the values
    into the FP64 matrix `held()`, check its symmetry (`check_symmetry`),
    scale it (`scale_held`) and copy it to the factors' precision
    (`_to_factors`); after each factorization, count the perturbed pivots
    (`count_pivots`); each solve by `solve_held` or `solve_columns`; a
    failure discards the solver (`discarded_on_failure`)."""

    def _set_factor_options(self, symmetric: bool, factor_dtype: str | None, refine: int | None) -> None:
        factor_dtype, refine = resolve_factor_options(factor_dtype, refine)
        check_factor_options(factor_dtype, refine)
        refine = refine if refine in REFINE_RULES else int(refine)
        #: True once the solver has fallen back from FP32 to FP64 factors
        #: (`_fall_back`); `warp_linear.cudss_factors` drops such a solver at
        #: the start of the next run, whose key still says FP32.
        self.fell_back = False
        run = current_run()
        if (refine == "auto" and run_refinement()["fallen_back"]) or (
            refine == "stagnation" and run is not None and run.refinement["stagnation_fp64_step"]
        ):
            # The run has fallen back (`_fall_back`), or the time step being
            # solved retries on FP64 factors (`attempt_failed`): a solver
            # made now factors in FP64.
            factor_dtype, self.fell_back = "float64", True
        self.symmetric, self.factor_dtype, self.refine = bool(symmetric), factor_dtype, refine
        self.rowwise_tol, self.near_tol, self.guard_refines = guard_thresholds(factor_dtype, self.refine)
        #: The cache that keeps this solver, set by whoever keeps it (`discard`).
        self.registry = None
        #: The run in progress when the solver was made (`current_run`), or
        #: None: `evict_other_settings` keeps a live run's solvers.
        self.run = current_run()
        self.factor_matrix = None

    def _make_solver(self, matrix, reordering: str | None = None, host_threads: int | None = None) -> None:
        """The matrix the factors are made from (`matrix` itself in FP64, a
        float32 copy of its values on its pattern in FP32), the right-hand
        side of the factors' precision (`rhs`), and the solver
        (`make_solver`)."""
        cp = self.cp
        self._solver_args = (reordering, host_threads)
        if self.factor_dtype == "float64":
            self.factor_matrix = matrix
        else:
            import cupyx.scipy.sparse as csp

            self.factor_matrix = csp.csr_matrix(
                (matrix.data.astype(cp.float32), matrix.indices, matrix.indptr), shape=matrix.shape
            )
        self.rhs = cp.zeros(matrix.shape[0], dtype=self.factor_dtype)
        self.solver = make_solver(
            self.factor_matrix, self.rhs, symmetric=self.symmetric, reordering=reordering, host_threads=host_threads
        )

    def _fall_back(self, reason: str) -> None:
        """refine="auto" whose refinement stalled (`_refine_auto`): a new
        solver of FP64 factors of the same scaled matrix `held()`, analysed
        and factored here with the settings of the one it replaces
        (`make_solver`), kept by this object (its later analyses, as
        cudss_reuse.py's `_plan` makes them, read `factor_dtype` and stay
        FP64), and FP64 factors for every solver the run makes after it
        (the run's record, `run_refinement`, "fallen_back"). The backward error test takes FP64's
        thresholds. Warns once per run (CudssFallbackWarning)."""
        t = time.perf_counter()
        cp = self.cp
        self.solver.free()
        self.solver = None
        self.factor_dtype, self.fell_back = "float64", True
        self.rowwise_tol, self.near_tol, self.guard_refines = guard_thresholds("float64", self.refine)
        self._make_solver(self.held(), *getattr(self, "_solver_args", (None, None)))
        self.solver.plan()
        self.solver.factorize()
        cp.cuda.Stream.null.synchronize()
        count_pivots(self.solver)
        seconds = time.perf_counter() - t
        STATS["fallbacks"] += 1
        STATS["seconds_fallback"] += seconds
        record = run_refinement()
        record["fallbacks"] += 1
        record["seconds_fallback"] += seconds
        if not record["fallen_back"]:
            record["fallen_back"] = True
            warnings.warn(
                f"FP32 factors fall back to FP64 factors for the rest of the run: {reason}",
                CudssFallbackWarning,
                stacklevel=4,
            )

    def _to_factors(self) -> None:
        """The scaled FP64 values of `held()` into the matrix the solver
        factors, in its precision (nothing in FP64: the two are one)."""
        if self.factor_matrix is not self.held():
            self.factor_matrix.data[...] = self.held().data


class CudssSolver(FactorOptions):
    """Analysis once for one BSR matrix whose pattern does not change, then
    `factor(A)` for new values and `back_solve(b)` for each right-hand side
    (FEBio: LinearSolver::Factor and BackSolve); `solve` is the two in one.

    The solver is made for one vector, and `back_solve_many` solves any
    number of right-hand sides on the same factors, in one call of cuDSS's
    solve phase (_cudss_backend.solve_columns). So Newton's solves and a
    matrix right-hand side, as the forward sensitivities have, share one
    analysis and one set of factors.

    Args:
        A: The BSR matrix whose pattern is analysed.
        symmetric: The symmetric indefinite type (LDL^T) in place of
            GENERAL, for symmetric matrices only (`check_symmetry`).
        factor_dtype: "float64" or "float32"; where not given, the run's
            (`factor_options`), else FACTOR_DTYPE.
        refine: Steps of refinement of every back-solve, 0 or 1, or "auto" or "stagnation"
            with FP32 factors; where not given, as `resolve_factor_options`
            makes it.
    """

    def __init__(self, A, symmetric: bool = False, factor_dtype: str | None = None, refine: int | None = None):
        cp, csp, _ = _modules()
        if not A.values.device.is_cuda:
            raise CudssUnavailable('the "cudss" linear solver runs on a CUDA device')
        self.cp = cp
        self._set_factor_options(symmetric, factor_dtype, refine)
        self.n = A.nrow
        self.device = A.values.device
        # The backward error test's Warp views and output buffers (`check`).
        self._check_views, self._check_out = {}, {}
        # The scaling of the matrix factored (`scale_held`), set before the
        # analysis and again by each `factor`.
        self.scale = None
        with cp.cuda.Device(self.device.ordinal):
            indptr, indices, self.gather, self.nnz = _csr_pattern(cp, A)
            # The block pattern, kept to recognise the same pattern in a
            # matrix that lives in other buffers.
            self.offsets = cp.asarray(A.offsets)[: self.n + 1].copy()
            self.columns = cp.asarray(A.columns)[: self.nnz].copy()
            data = cp.asarray(A.values).reshape(-1)[self.gather]
            self.matrix = csp.csr_matrix((data, indices, indptr), shape=(3 * self.n, 3 * self.n))
            check_symmetry(self, self.matrix, force=True)
            # The analysis reads the values (the matching's permutation and
            # scaling are computed there and kept for every factorization),
            # so it sees the matrix as it will be factored: S M S.
            scale_held(self, self.matrix)
            self._make_solver(self.matrix)
            self._to_factors()
            t = time.perf_counter()
            self.solver.plan()
            cp.cuda.Stream.null.synchronize()
            STATS["analyses"] += 1
            STATS["seconds_analysis"] += time.perf_counter() - t
        #: Counts the factorizations: what tells one set of factors from the next.
        self.generation = 0

    def held(self):
        """The CSR matrix whose factors the solver holds, S M S (rewritten in
        place and scaled by each `factor`; `scale_held`)."""
        return self.matrix

    def same_pattern(self, A) -> bool:
        cp = self.cp
        if A.nrow != self.n or A.nnz_sync() != self.nnz:
            return False
        with cp.cuda.Device(self.device.ordinal):
            return bool(
                cp.array_equal(cp.asarray(A.offsets)[: self.n + 1], self.offsets)
                and cp.array_equal(cp.asarray(A.columns)[: self.nnz], self.columns)
            )

    def factor(self, A) -> int:
        """Factor A, which has the pattern of the analysis. The factors stay
        until the next call. Returns their generation number."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self):
            # New values into the buffer the solver was planned with.
            self.matrix.data[...] = cp.asarray(A.values).reshape(-1)[self.gather]
            check_symmetry(self, self.matrix)
            scale_held(self, self.matrix)
            self._to_factors()
            self.solver.factorize()
            cp.cuda.Stream.null.synchronize()
            count_pivots(self.solver)
        self.generation += 1
        return self.generation

    def back_solve(self, b: wp.array) -> wp.array:
        """x with A x = b for the A last factored. A solution that fails the
        backward error test (`check`), NaN and infinity included, raises
        CudssNumericalError, and the solver is dropped (`discard`)."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self):
            # The solver holds S M S (`scale_held`): y of (S M S) y = s b, x = s y.
            y = solve_held(self, cp.asarray(b).reshape(-1) * self.scale)
            out = wp.empty(self.n, dtype=wp.vec3d, device=self.device)
            cp.asarray(out).reshape(-1)[...] = y * self.scale
            cp.cuda.Stream.null.synchronize()
        return out

    def back_solve_many(self, B: wp.array, chunk: int = 0) -> wp.array:
        """X with A X = B for the A last factored; B and X of shape
        (k, n) vec3d, one right-hand side per row. All k in one call of
        cuDSS's solve phase, or at most `chunk` per call where that is
        above zero (a bound on the memory of the solve). Refused on
        factors made without AUTO pivoting (`refuse_many_without_pivoting`)."""
        refuse_many_without_pivoting(self)
        cp = self.cp
        k = B.shape[0]
        wp.synchronize_device(self.device)
        out = wp.empty((k, self.n), dtype=wp.vec3d, device=self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self):
            check_symmetry(self, self.matrix, force=True)
            solve_columns(self, cp.asarray(B).reshape(k, 3 * self.n), cp.asarray(out).reshape(k, 3 * self.n), chunk)
        return out

    def solve(self, A, b: wp.array) -> wp.array:
        self.factor(A)
        return self.back_solve(b)

    def close(self) -> None:
        self.solver.free()
        # The pattern arrays go with the analysis; a holder of old factors
        # only reads `generation`, so it need not keep them.
        self.matrix = self.factor_matrix = self.rhs = self.gather = self.offsets = self.columns = self.scale = None
        # The views of the scaling point at memory freed with it.
        self._scale_view = self._scale_step = self._scale_step_view = None
        self._check_views, self._check_out = {}, {}
        self._abs_matrix = None  # |M| of refine="stagnation" (cudss._abs_held)
        # CuPy's pool keeps the blocks freed here, and the arrays of a new
        # pattern of another size cannot reuse them: with an analysis at
        # nearly every reformation the pool otherwise takes the card while
        # Warp's own allocations fail (docs/design/linear_solve.md, "CuPy's
        # pool and a pattern that changes size"). The pool is per device.
        with self.cp.cuda.Device(self.device.ordinal):
            self.cp.get_default_memory_pool().free_all_blocks()


# One solver, with its analysis, per size of system. A structural matrix
# keeps its pattern for the life of a System, so the analysis is done once.
# With contact the pattern follows the pairs: the analysis is then repeated
# whenever the pattern differs from the last one, and only then. A solver
# whose factorization or solve fails leaves the cache (`discard`).
_SOLVERS: dict = {}


def solver_for(A) -> CudssSolver:
    """The solver for the device and size of A, with an analysis of A's
    pattern: the one at hand while the pattern stays, a new one otherwise.
    It serves one vector and any number of columns alike. A solver is kept
    per setting it was made with as well (`settings_key`), so that one made
    with other settings is not handed out, and is of the type in force
    (`symmetric_in_force`) (appended to the key:
    warp_linear.drop_cudss_solvers reads its first two entries); a new one
    drops those of its size kept under other settings first, unless a run
    in progress made them (`evict_other_settings`)."""
    key = (A.values.device.alias, A.nrow, *settings_key())
    solver = _SOLVERS.get(key)
    if solver is None or not solver.same_pattern(A):
        if solver is None:
            evict_other_settings(_SOLVERS, key)
        else:
            del _SOLVERS[key]  # first, so a failed analysis leaves no closed solver behind
            # Factors handed out from the old solver are no longer valid.
            solver.generation = -1
            solver.close()
        solver = _SOLVERS[key] = CudssSolver(A, symmetric=symmetric_in_force())
        solver.registry = _SOLVERS
    return solver


def reset() -> None:
    """Forget every solver and zero the counters (for tests and measurements)."""
    for solver in _SOLVERS.values():
        solver.generation = -1  # factors handed out are no longer valid
        solver.close()
    _SOLVERS.clear()
    reset_stats()
    global _said_one_column  # noqa: PLW0603
    _said_one_column = False


def solve(A, b: wp.array) -> wp.array:
    """Solve A x = b with cuDSS, reusing the analysis while the pattern stays."""
    return solver_for(A).solve(A, b)
