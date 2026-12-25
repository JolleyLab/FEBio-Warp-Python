# Options of the linear solve

Every option of the linear solve that a run can ask for, every setting that holds for every cuDSS
solve, and the linear presets, on one page, with what belongs to NVIDIA cuDSS and what is ours.
What is said of cuDSS here is our reading of a library that the cuDSS developers know far better
than we do; corrections are welcome. Which solver to use and what each approach does is in
[linear_solvers.md](linear_solvers.md); the design and its reasons are in
[linear_solve.md](design/linear_solve.md#linear-presets); `tests/test_solver_options_doc.py` keeps
this page in step with the code.

A key is set on the command line (the flag), in a run file (the key), or as an argument of `run`
(`contact_pattern` is an argument of `build_system`). The order of precedence: the physics preset,
then the linear preset, then a key given by itself; at each level the command line comes before
the run file.

## Keys

"In cuDSS, or ours" says whose code does the work: cuDSS's, with the configuration parameter
named; ours, in this package; or both. "Exploration only" means a result made so is not one to
report.

`analysis_gate`, `pattern_pad` and `stagnation_fp64_after` widen `cudss-lazy` and `refine="stagnation"` for screening runs. With
`analysis_gate` above 0 the matrix cuDSS factors can leave out small blocks of the tangent, so
those runs are exploration only and refuse gradients; at `0` and `pattern_pad="none"`, their
defaults, `cudss-lazy` is exactly as before. `nd_nlevels` and `constrained_rows` change the time of a solve
and not its solution. A preset that does not list one of these five leaves it unset.

| Key (flag) | Values (default first) | In cuDSS, or ours | What it does | When to use | Accuracy | Status | Refused when | Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `linear_preset` (`--linear-preset`) | none, `fp64`, `fp64-lazy`, `fp64-lazy-symmetric`, `fp32-refine1`, `fp32-auto`, `fp32-stagnation-symmetric`, `fp32-refine0-gated`, `fp32-refine0-gated-symmetric`; the old names in [Presets](#presets); a name added by `register_linear_preset` | ours (cuDSS has no presets) | Sets the keys below at once ([Presets](#presets)), the last five where it lists them; none: the solve of a run without one, as `fp64` | To name a whole solve in one word | That of the keys it sets | supported; each preset's own in [Presets](#presets) | The name is not a preset; a cuDSS preset without cuDSS or on the CPU; a preset beside `nonlinear="reuse"`, unless `cudss-reuse` is given over it | `tests/test_linear_presets.py` |
| `linear_solver` (`--linear-solver`) | `auto`, `direct`, `sparse`, `cudss`, `cudss-lazy`, `cudss-padded`, `cudss-reuse`, `cg`, `bicgstab`, `gmres`, or a name added by `warp_linear.register` | ours (which solver is called; when the analysis is redone or kept) | `auto`: cuDSS on a GPU where it is installed, SciPy's sparse LU (`direct`, also named `sparse`) elsewhere. `cudss` analyses again at a new pattern; `cudss-lazy` keeps the analysis while the blocks outside it are zero; `cudss-padded` keeps the union of every pattern; `cudss-reuse` preconditions GMRES with earlier factors. `cg`, `bicgstab`, `gmres`: Warp's iterative methods | `auto` for results to report; `cudss-lazy` for contact that changes often; the others for comparing methods and measuring speed | The cuDSS methods: every solve passes the backward error test; `direct`: SciPy's LU as it returns; the iterative ones: their own tolerance | default `auto`; supported: the others | The name is not a method; a method that is not installed (cuDSS, or SciPy for `direct`); a cuDSS method on the CPU | `tests/test_linear_solvers.py`, `tests/test_cudss_reuse.py` |
| `contact_pattern` (`--contact-pattern`) | `pairs`, `neighbours`, `near` | ours (the assembled pattern) | The block pattern of an edge-to-surface sliding contact: `pairs`, the blocks of the pairs in hand (FEBio's); `neighbours` adds zero blocks over the facets around each pressing point's facet, so a slide to the next facet keeps the pattern; `near` does so for every point within a mean facet edge, pressing or not, and only at a new analysis | `neighbours` or `near` with `cudss-lazy` for contact that changes often, `near` where new points keep coming into contact; `pairs` otherwise | The same matrix, run and gradient: only zero blocks are added | default `pairs`; supported: `neighbours`, `near` | The value is not one of the three | `tests/test_contact_pattern.py` |
| `factor_dtype` (`--factor-dtype`) | `float64`, `float32` | both (cuDSS factors in the matrix's type, with `PIVOT_EPSILON` pinned per precision; ours: the float32 copy, the FP64 residual and the test) | The precision of the factors. `float32` factors a float32 copy of the matrix scaled in FP64; the residual, the refinement and the backward error test stay in FP64 | `float64` for results to report; `float32` for measuring speed, most of all on a symmetric stiffness solved with `symmetric` | `float64`: the backward error test at FP64's threshold. `float32`: a looser test, which does not bound the forward error on an ill-conditioned tangent; Newton's FP64 residual holds the run to its equations | default `float64`; exploration only: `float32` | `float32` with a solver that is not cuDSS's; a gradient (the adjoint, a sensitivity) on `float32` factors, with any `refine` | `tests/test_cudss_precision.py`, `tests/test_cudss_run_options.py` |
| `refine` (`--refine`) | unset (`0` with `float64`, `1` with `float32`), `0`, `1`, `auto`, `stagnation` | ours (cuDSS's own `IR_N_STEPS` pinned at 0; the loop, stopping rules and fallback are ours) | Steps of refinement after every cuDSS back-solve, x += M^-1 (b - M x) with an FP64 residual. `auto`: refined until the forward error estimate is within `cudss.AUTO_TOL`; where it stalls, FP64 factors for the rest of the run. `stagnation`: refined until the backward error stops improving; a stalled solve is redone on FP64 factors, and the retries of a step use FP64 factors after the second failed attempt of a step, or on its last retry, back to FP32 at the next step | Leave unset; `auto` where FP32 factors should guard their own accuracy | `1` reduces the forward error of FP32 factors by orders on an ill-conditioned tangent; `auto` estimates it and falls back to FP64 | default: unset; supported: `1` with `float64`; exploration only: every value with `float32` | Not `0` with a solver that is not cuDSS's; `auto` or `stagnation` without `float32`; gradients and several right-hand sides under `stagnation` | `tests/test_cudss_refine_auto.py`, `tests/test_cudss_precision.py`, `tests/test_cudss_refine_stagnation.py` |
| `pivot` (`--pivot`) | `AUTO`, `NONE`, `GLOBAL_COL`, `GLOBAL_ROW`, `DIAGONAL`, `LOCAL_BLOCK`, `BUNCH_KAUFMAN` | both (cuDSS `PIVOT_TYPE`; ours: the refusals and the read-back) | cuDSS's pivoting, by its PivotType name without the `PIVOT_` prefix; `NONE` factors without pivoting, which can be faster | `AUTO` always; another for measuring speed, with no gradient | `AUTO`: cuDSS's own. Another: small or zero pivots can lose accuracy, and the backward error test is the only guard; the log says "exploration only" | default `AUTO`; exploration only: the others | Not `AUTO` with a solver that is not cuDSS's; a gradient (the adjoint, a sensitivity, several right-hand sides) on factors made without `AUTO` | `tests/test_cudss_run_options.py`, `tests/test_cudss_settings.py` |
| `symmetric` (`--symmetric`, `--no-symmetric`) | `false`, `true` | both (cuDSS matrix type, `GENERAL` or `SYMMETRIC` with the `LOWER` view; ours: the symmetry check) | `true` factors LDL^T of the lower triangle in place of LU, and checks that the matrix is symmetric at each analysis, every few factorizations and before several right-hand sides | A symmetric stiffness; the run checks the matrix, not the input's `symmetric_stiffness` | The same solution on a symmetric matrix; one that is not symmetric is refused, not solved wrong | default `false`; supported: `true` | `true` with a solver that is not cuDSS's; a tangent that is not symmetric (ends the run) | `tests/test_cudss_run_options.py`, `tests/test_cudss_precision.py` |
| `analysis_gate` (`--analysis-gate`) | `0`, a number > 0 | ours (when the analysis is kept; cuDSS analyses and factors what it is given) | With `cudss-lazy`: the analysis is kept where the blocks outside its pattern have a Frobenius norm at most this times that of the blocks outside the solver's first pattern (what contact added since the start), and those blocks are left out of the factored matrix. `0`: kept only where they are zero, the lazy rule, exact | `0` always; above 0 for screening many forward runs where contact changes the pattern often | `0`: exact. Above 0: the factored matrix is not the tangent; Newton's residual is untouched, so a run converges to the same equations within its tolerances, by other iterates. Check the end state against `fp64` | default `0`; exploration only: above 0 | Not a number >= 0; above 0 with a solver other than `cudss-lazy`; a gradient or several right-hand sides on factors made with it | `tests/test_cudss_lazy_gate.py` |
| `pattern_pad` (`--pattern-pad`) | `none`, `keep_last` | ours (the pattern cuDSS analyses) | With `cudss-lazy`: `keep_last` analyses the matrix's pattern united with its own pattern at the analysis before (zero blocks), so a contact pair that moves back finds its blocks there | `none` always; `keep_last` beside a gate, for screening | The padded blocks are zero: the same matrix, run and gradient; alone it only adds zero blocks | default `none`; supported: `keep_last`, exploration only beside a gate above 0 | Not one of the two; `keep_last` with a solver other than `cudss-lazy` | `tests/test_cudss_lazy_gate.py` |
| `stagnation_fp64_after` (`--stagnation-fp64-after`) | unset (`2`), a whole number >= 1 | ours | With `refine="stagnation"`: the failed attempts of a time step after which its retries solve on FP64 factors; a step's last retry always does. `1`: after the first; a large value: on the last retry only | Leave unset; another value for studying where FP32 retries pay | As `refine="stagnation"` | default: unset; exploration only | Not a whole number >= 1; with a `refine` other than `stagnation` | `tests/test_cudss_lazy_gate.py`, `tests/test_cudss_refine_stagnation.py` |
| `nd_nlevels` (`--nd-nlevels`) | unset (cuDSS's own, `10`), a whole number from 1 to 20 | cuDSS (`ND_NLEVELS`) | The levels of the nested dissection by which cuDSS orders the matrix | Unset; on a large model, time 11 to 13 against it: the best value depends on the matrix and the card | Another ordering: the same solution to round-off, and every solve passes the same test | default: unset; supported: the others | Not a whole number from 1 to 20; with a solver that is not cuDSS's | `tests/test_cudss_constrained_rows.py` |
| `constrained_rows` (`--constrained-rows`) | `keep`, `leave_out` | ours (the matrix cuDSS is given) | With `cudss-lazy`: `leave_out` gives cuDSS the matrix without its identity rows, those of the nodes constrained in all three components, whose solution is their right-hand side. They are found from the matrix at each analysis and checked at every later one; where one is no longer an identity row the analysis is made again with it | `leave_out` where many nodes are prescribed, as a rigid tool's surface moved into a model | The same solution to round-off, and gradients | default `keep`; supported: `leave_out` | Not one of the two; `leave_out` with a solver other than `cudss-lazy` | `tests/test_cudss_constrained_rows.py` |

## Keys of a step

Not of the linear solve: the tolerances and time steps of the input's analysis steps. A run file
sets them in one step with a table `[step.N]`, N the step's `id` in the input; a flag sets them in
every step the run solves. The order is the input, `[control]`, `[step.N]`, the flags; nothing has a
value of its own ([run_path.md](design/run_path.md), section 2; `tests/test_runfile_steps.py`).

| Key (flag) | What it sets in the step | Refused in `[step.N]` when |
| --- | --- | --- |
| `dtol` (`--dtol`), `etol` (`--etol`), `rtol` (`--rtol`) | The solver's tolerance; 0 switches the test off | Below 0 |
| `dtmax` (`--dtmax`) | The time stepper's largest step | Not above 0; no time stepper, or `fixed_grid`; `dtmax` is on a load curve |
| `dtmin`, `max_retries` | The time stepper's smallest step and its retries | Below 0; no time stepper, or `fixed_grid`; a `dtmin` above `dtmax` or with `dtforce`, which limits nothing |
| `first_step` (`--first-step`) | `step_size`, with `time_steps` so that the step keeps its length | Not above 0; below `dtmin`; not the size the time stepper starts with (above `dtmax` or its load curve, `dtforce`, a must point before its end); the length is not a whole number of them; the run starts inside the step |

A table is refused too for an `id` the run does not have, or a step that ends at or before the
start. A flag passes such a step with a line, and is refused where it acts in none.

## Always on

Not keys of a run: every cuDSS solve has them. The cuDSS settings are pinned before every analysis
(`cudss.pin_settings`) and read back by `tests/test_cudss_settings.py`, so a solve does not depend
on the cuDSS release installed.

| What | In cuDSS, or ours | Note |
| --- | --- | --- |
| The backward error test of every solve, row by row in FP64 | ours | With FP64 factors, or `refine="stagnation"`, a failing solution is refined once on the same factors; with other FP32 factors the test does not refine. One that still fails is refused and Newton cuts the step (`cudss.check`; `tests/test_cudss_guard.py`) |
| The scaling before factoring | ours | A symmetric equilibration of the matrix in FP64 before every analysis and factorization (`cudss.scale_held`; `tests/test_cudss_scaling.py`) |
| Matching | cuDSS (`MATCHING_ALG`), pinned by us | `NONE`, where cuDSS's own default is `AUTO`: the scaling does its work, and the analysis then depends on the pattern alone. `cudss.MATCHING = "AUTO"` restores it |
| Reordering | cuDSS (`REORDERING_ALG`), pinned by us | cuDSS's `DEFAULT`; `cudss_reuse.REORDERING` changes it |
| Deterministic mode | cuDSS (`DETERMINISTIC_MODE`), pinned by us | Off, cuDSS's default: two runs can differ in the last digits. `cudss.DETERMINISTIC = True`, with Warp's deterministic mode, for runs that should repeat; it solves one right-hand side at a time |
| Every other setting of `cudss.SETTINGS` | cuDSS (`PIVOT_THRESHOLD`, `PIVOT_EPSILON_ALG`, `USE_SUPERPANELS`, `HYBRID_MEMORY_MODE`, `HYBRID_EXECUTE_MODE`, `DOWNCAST_FACTORS`, `EMULATION_MANTISSA_BIT_COUNT`, `MEMORY_OPTIMIZATION_SETTING`, `FORCE_NONSYMMETRIC_MATCHING`, `FACTORIZATION_ALG`, `SOLVE_ALG`), pinned by us | cuDSS 1.0.0's defaults. `PIVOT_TYPE`, `PIVOT_EPSILON` and `IR_N_STEPS` are under the keys above |

## Keys of the start and the States kept

Not of the linear solve: where a run file starts and which States it leaves
([run_path.md](design/run_path.md), section 2; `tests/test_runfile_start.py`).

| Key (flag) | What it does | Refused when |
| --- | --- | --- |
| `restart` (`--restart`) | The State file the run continues from | It does not fit the model; the run would write over it or the plot file, log, record or a State of the run that wrote it |
| `restart_sha256` | The sha256 of the `restart` file, checked when the run file is read; a file given by `--restart` is not checked | Another digest; no `restart`, or its file is missing |
| `dump` (`--dump`) | The last State every so many time steps, one file replaced each time | Not `true`, `false` or a whole number from 1 |
| `keep` | A list of times: the State at each, in a file of its own, `<output stem>_state_t<time>.npz`; a `restart` for another run | Not times from 0, or two that would have one file name; one at or before the start. After the output is written, with exit code 3: a time with no State |

## Presets

A linear preset sets every key above (the last three only where it lists them); a key given by
itself overrides the preset. The names are mechanical: a preset's name reads as its keys
(`fp32-refine1`: FP32 factors, one refinement with an FP64 residual; `-lazy`: `cudss-lazy` on the
`neighbours` pattern; `-symmetric`: `symmetric=true`; `-gated`: `analysis_gate=0.1` with
`pattern_pad="keep_last"`).
Every preset keeps `pivot="AUTO"`, which is given by itself. An old name is accepted wherever a
name is, expands to the same keys, and the run's line names both:
`linear preset: fp32-copy-fp64-refine (now fp32-refine1), exploration only → ...`. The line of a
preset whose status is "exploration only" says so.

The table is rendered from `LINEAR_PRESETS` and `LINEAR_PRESET_INFO` of `analysis/choices.py` by
`uv run tools/render_registers.py`; edit those, not the table. The speeds in it were measured with
`tools/measure_newton.py` on the three public mitral inputs of `examples/` (cuDSS 1.0.0): every
setting kept fp64's Newton counts and an end state within 2e-12 mm of fp64's, but the gated ones,
whose factored matrix can differ from the tangent and which have no speeds in the table yet.

| Preset | Expands to | Status | When to use | Old name |
| --- | --- | --- | --- | --- |
| `fp64` | `linear_solver="auto"`, `contact_pattern="pairs"`, `factor_dtype="float64"`, `refine=0`, `pivot="AUTO"`, `symmetric=false` | default | Results to report; runs on a CPU as well. A run without a preset solves so |  |
| `fp64-lazy` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float64"`, `refine=0`, `pivot="AUTO"`, `symmetric=false` | supported | The same results, faster where contact changes the pattern often; 1.16-1.23 times as fast as fp64 on the public mitral inputs on a GPU with high FP64 throughput, 1.03-1.31 on GPUs with low |  |
| `fp64-lazy-symmetric` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float64"`, `refine=0`, `pivot="AUTO"`, `symmetric=true` | supported | fp64-lazy on a model with a symmetric stiffness; LDL^T can cost less than LU where factorization dominates the run (a large model). On the public mitral inputs the symmetric type alone was 0.95-1.01 times as fast as fp64, no gain. The run checks the matrix and refuses one that is not symmetric |  |
| `fp32-refine1` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float32"`, `refine=1`, `pivot="AUTO"`, `symmetric=false` | exploration only | Measuring speed. FP32 factors pay on GPUs with low FP64 throughput (1.22-1.36 times as fast as fp64 on the public mitral inputs), less on one with high (1.10-1.13, behind fp64-lazy); no gradients | `fp32-copy-fp64-refine` |
| `fp32-auto` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float32"`, `refine="auto"`, `pivot="AUTO"`, `symmetric=false` | exploration only | Measuring speed with the accuracy guarded; FP64 factors for the rest of the run where refinement stalls; no gradients | `fp32-copy-fp64-auto` |
| `fp32-stagnation-symmetric` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float32"`, `refine="stagnation"`, `pivot="AUTO"`, `symmetric=true` | exploration only | Measuring speed on a model with a symmetric stiffness; no gradients. Slower than fp64 on one of the public mitral inputs on every GPU measured | `fp32-copy-fp64-stagnation-symmetric` |
| `fp32-refine0-gated` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float32"`, `refine=0`, `pivot="AUTO"`, `symmetric=false`, `analysis_gate=0.1`, `pattern_pad="keep_last"` | exploration only | Screening many forward runs fast where contact changes the pattern often: fewer analyses, by leaving small contact blocks out of the factored matrix; no gradients. Check the end state against fp64 |  |
| `fp32-refine0-gated-symmetric` | `linear_solver="cudss-lazy"`, `contact_pattern="neighbours"`, `factor_dtype="float32"`, `refine=0`, `pivot="AUTO"`, `symmetric=true`, `analysis_gate=0.1`, `pattern_pad="keep_last"` | exploration only | fp32-refine0-gated on a model with a symmetric stiffness; LDL^T can cost less than LU where factorization dominates the run (a large model). The run checks the matrix and refuses one that is not symmetric |  |

A package built on this one adds a preset of its own with `register_linear_preset(name, base,
overrides, status=..., when=...)`: a name `<prefix>-<rest>` not starting with `fp32` or `fp64` in any case,
a built-in preset as its base, and keys of the table above over it, each meaning what it means
given by itself. Its status is not above its base's, and is "exploration only" with FP32 factors,
a `pivot` other than `AUTO` or an `analysis_gate` above 0. It is then asked for as a built-in one is, and the run's line says what it stands for:
`linear preset: myproject-reported = fp64-lazy-symmetric + pivot="NONE", exploration only → ...`.
The package must be imported before the command line parses, by a wrapper that then calls
`febio_warp.__main__.main`: the stock `python -m febio_warp` loads none.

## Choosing

For results to report, `fp64`, or `fp64-lazy` on a GPU where contact changes often. What each preset
does, when it pays and what it refuses is in [linear_solvers.md](linear_solvers.md#fp64-the-default);
the measurements, on three GPUs, are in the
[finding](../findings/2026-12-21_linear-presets-mitral-gpus.md).
