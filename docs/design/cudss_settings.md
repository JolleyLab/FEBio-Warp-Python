# cuDSS settings on two valve inputs (Tesla P100)

December 4, 2026. Measured at `888a22b`. The settings were surveyed for the forward run, with decision [L3](linear_solve.md#7-decision-points) (symmetry) in view. The detail of the linear solve is in [linear_solve.md](linear_solve.md), section 6, and what a valve closure asks of cuDSS is in [cudss_needs.md](cudss_needs.md).

**Status, December 7, 2026.** A dated record, kept for its measurements. Three things to know before using it:

- It was measured with cuDSS 0.8.0.10, on one GPU model. Only the matching row has been repeated on a later release (cuDSS 1.0, below), on another GPU.
- The symmetric type is not adopted and not built. It is measured below for Newton's matrix only. The exact tangent that the adjoint solves with is not symmetric under a follower pressure ([linear_solve.md](linear_solve.md), section 6), so the adjoint keeps the general type. For now Newton keeps it too, which leaves one path for both solves. That is our present reading, not a settled choice.
- These are our measurements of a library we use, not statements about cuDSS in general. The cuDSS developers know it far better than we do; corrections are welcome.

On two mitral valve inputs run to the end on a Tesla P100:

- **The analysis phase is about 60 % of cuDSS time, and no setting tried changed it.** It is repeated because contact changes the pattern.
- **The cuDSS defaults were the best general-type settings tried.**
- **The symmetric matrix type** (`SYMMETRIC` with the `LOWER` view) was the only setting that beat the defaults by more than the run-to-run spread with an unchanged answer: factorization 17 to 27 % faster, whole runs 4 to 8 % faster.

These are the first two phases of a survey; combinations, other inputs and confirming repeats were not run.

## The matching on cuDSS 1.0 (December 19, 2026)

cuDSS 1.0 made the matching (`AUTO`) its default, where 0.8 had it off; the row "Matching `AUTO`" of the table below was measured on 0.8 as a change from the defaults. Repeated on 1.0 as the step that pins every setting and turns the matching off ([linear_solve.md](linear_solve.md), "Every cuDSS setting is pinned"): cuDSS 1.0.0 (nvidia-cudss-cu13 1.0.0.35), nvmath-python 1.1.0, Warp 1.20.1, a Quadro RTX 8000 alone (the other card idle), `"cudss"`, the `febio_warp` preset, FP64, `tools/measure_newton.py`, three runs of each arm interleaved. Both arms scale the matrix first (`cudss.scale_held`), so with the matching off small pivots are handled by that scaling. Wall time and the seconds in cuDSS's analysis are medians of 3.

| Input | Wall, matching `AUTO` (s) | Wall, `NONE` (s) | Change | Analysis, `AUTO` (s) | Analysis, `NONE` (s) | Analyses |
| --- | --- | --- | --- | --- | --- | --- |
| Parametric_Mitral | 22.49 | 18.18 | −19 % | 8.27 | 4.14 | 113 |
| P2Prolapse_Mitral | 57.00 | 44.81 | −21 % | 23.46 | 11.65 | 210 |
| Dilation_Mitral (project 134, the clip) | 98.04 | 75.47 | −23 % | 48.79 | 26.95 | 396 |
| tv_small_deploy (`references/small_problems`) | 14.21 | 12.99 | −9 % | 3.05 | 1.98 | 121 |

- **The same run.** Steps, iterations, reformations, factorizations and back-solves are identical in every run of both arms, the end displacement agrees to ten digits, and no solve was refined or had a perturbed pivot.
- **The matching acts through the analysis**, as on 0.8: it halves the analysis time here and leaves the rest. The first run of the `NONE` arm on Parametric_Mitral took 24.9 s (the other two 18.2): it was the first run of that code, and is left in the median.
- **Why off.** The scaling does for small pivots what the matching's scaling did, and the matching's permutation and scaling are computed from the values the analysis sees and kept for every factorization after it, so a solve depended on which matrix the analysis happened to see (with the analysis on unscaled values, a tangent times 1e12 failed the backward error test under `AUTO`). What the matching would protect is a structurally zero diagonal, which true Lagrange multipliers give; none is built (`laugon` LAGMULT is refused).
- **On 478 small inputs** (the inputs of `references/small_problems` that a run can take, `"cudss"`, the `febio_warp` preset, or the defaults where the preset refuses an input): every input that ran with the matching on ran with it off, and none more; no solve was refined or refused in either arm. Ten inputs gave other counts; run twice more with the matching on and twice more off, each lies within the spread the matching-on runs show from one run to the next (sa_mc_clip_c 1,411 to 1,448 iterations with it on, 1,420 to 1,439 off), and no input needed more iterations off than on in every run.

## Setup

Both inputs are forward runs of FEBio-Warp, a FEBio-compatible finite element code on Warp. Every linear solve goes through cuDSS via nvmath-python's `DirectSolver`, with `blocking=True` and the cuDSS OpenMP threading layer. A new contact pattern triggers a new analysis.

| Input | Unknowns | Content | Steps / iterations | Factorizations / analyses |
| --- | --- | --- | --- | --- |
| P2Prolapse_Mitral (`references/febio/originals/cardiofem/valve_pressurization/mitral_p2prolapse.feb`, also FEBio model repository project 134) | 44,646 | Lee-Sacks shells, 100 nonlinear springs, self-contact, mass damping; BFGS | 254 / 1,567 | 315 / 166 |
| Parametric_Mitral (FEBio model repository, project 153) | 30,462 | 4,820 quad4 shells, 144 trusses, contact potential; BFGS | 130 / 811 | 167 / 87 |

Both run with FEBio-Warp's `febio_warp` preset: smooth contact and the exact material tangent. Scalar CSR has 2.4 to 2.5 M nonzeros (P2Prolapse) and 1.7 M (Parametric_Mitral).

**Versions:** cuDSS 0.8.0.10 (`nvidia-cudss-cu12`), nvmath-python 1.0.1, CuPy 14.2.0, Warp 1.20.0 (CUDA 12.9 build), driver 580.178.04, Tesla P100-PCIE-16GB (sm_60).

**Method:**

- Each run was `tools/measure_newton.py` with the flags of `FEBIO_WARP` (`analysis/choices.py`). The cuDSS settings were applied by wrapping nvmath-python's `DirectSolver.__init__`, `plan`, `factorize` and `solve` for the run, with no library change.
- Each phase was timed with a device synchronization on both sides.
- Runs went eight at a time, one per GPU, three repeats per setting. Every batch carried a baseline run on a rotating GPU.
- Each run was gated against a reference run of the same input: largest displacement difference ≤ 0.5 %, chord force ≤ 1 %, contact area ≤ 1 %, same steps, iterations within 2 %.

## Where the time goes

cuDSS takes 58 to 69 % of a run. The analysis is its largest phase, because contact changes the pattern on about every second factorization. These are single runs, alone on one GPU, with default settings.

| Phase | P2Prolapse: s (share of run) | per call | Parametric_Mitral: s (share of run) | per call |
| --- | --- | --- | --- | --- |
| Analysis (reordering, symbolic) | 23.7 (41 %) | 143 ms × 166 | 8.0 (36 %) | 92 ms × 87 |
| Factorization | 12.4 (21 %) | 39 ms × 315 | 3.3 (15 %) | 20 ms × 167 |
| Solve | 3.8 (7 %) | 2.3 ms × 1,618 | 1.5 (7 %) | 1.8 ms × 840 |
| **cuDSS total** | **39.8 (69 %)** | | **12.8 (58 %)** | |
| Rest: assembly, contact search, Newton on the host | 18.1 (31 %) | | 9.4 (42 %) | |
| **Run** | **57.9** | | **22.2** | |

The median `lu_nnz` is 16.3 M (P2Prolapse) and 9.6 M (Parametric_Mitral).

With eight runs on eight GPUs at once (host threads 4 per run), these phases slowed by different amounts:

- the analysis, by 4 to 12 %;
- the rest of the run, by 11 to 17 %;
- the factorization, by 0.1 to 1 %;
- the solve, by 1 to 2 %.

The analysis behaves like host work under load.

## Settings compared

The table changes one setting at a time from the cuDSS defaults. Each value is the median of 3 runs. Wall time is divided by the baseline's in the same batches. Every completed run with the general solver had exactly the baseline's steps, iterations, factorizations and analyses, and passed every accuracy gate. The baseline varied across batches by 4.6 % (P2Prolapse) and 5.0 % (Parametric_Mitral) on cuDSS seconds.

| Setting | P2Prolapse: cuDSS s | factorization s | wall / baseline | Parametric_Mitral: cuDSS s | factorization s | wall / baseline |
| --- | --- | --- | --- | --- | --- | --- |
| Defaults (`GENERAL`, `PIVOT_AUTO`, reordering `DEFAULT`, superpanels on, `host_nthreads` −1) | 41.12 | 12.38 | 1.000 | 13.28 | 3.33 | 1.000 |
| **`SYMMETRIC` + `LOWER`** | **37.59** | **9.96** | **0.934** | **12.40** | **2.78** | **0.963** |
| **`SYMMETRIC` + `LOWER` + `PIVOT_NONE`** | **36.57** | **8.98** | **0.918** | **11.96** | **2.41** | **0.934** |
| Reordering `NESTED_DISSECTION` | 41.09 | 12.37 | 0.988 | 13.29 | 3.32 | 0.989 |
| Superpanels off | 41.14 | 12.91 | 0.997 | 13.00 | 3.34 | 0.973 |
| Solve algorithm `GENERAL` | 41.06 | 12.37 | 0.997 | 13.28 | 3.33 | 0.980 |
| Factorization algorithm `GENERAL` | 41.18 | 12.39 | 1.004 | 13.27 | 3.32 | 1.001 |
| `host_nthreads` 4 | 41.18 | 12.37 | 1.000 | 13.34 | 3.33 | 0.999 |
| `host_nthreads` 2 | 42.11 | 12.36 | 1.009 | 13.86 | 3.33 | 1.019 |
| `host_nthreads` 1 | 47.62 | 12.36 | 1.101 | 15.70 | 3.33 | 1.099 |
| Threading layer off | 48.54 | 12.38 | 1.121 | 15.74 | 3.33 | 1.112 |
| Matching `AUTO` | 58.82 | 13.18 | 1.282 | 19.83 | 3.55 | 1.255 |
| Reordering `AMD` | 100.82 | 56.26 | 1.953 | 32.92 | 16.97 | 1.809 |
| `"cudss-padded"` (union pattern: fewer analyses, more fill) | 52.30 | 18.52 | 1.220 | 14.39 | 3.70 | 1.090 |
| Factorization algorithm `MULTIBLOCK` | stopped at step 1 (3 of 3) | | | stopped at step 1 (3 of 3) | | |
| Reordering `COLAMD`, `BTF_COLAMD` (once each) | not run | | | timed out at 10 min (t = 0.0057 of 0.01) | | |

Only the symmetric type beats the defaults by more than the baseline's spread. Nothing in the table reduces the analysis: the best analysis time stays within 4 % of the default (superpanels off).

## The symmetric type

The symmetric type halved the fill and made the factorization 17 to 27 % faster; the unchanged analysis caps what the run gains.

| Measure | P2Prolapse: general | symmetric | symmetric + `PIVOT_NONE` | Parametric_Mitral: general | symmetric | symmetric + `PIVOT_NONE` |
| --- | --- | --- | --- | --- | --- | --- |
| `lu_nnz`, median (M) | 16.30 | 8.64 | 8.64 | 9.62 | 4.98 | 4.98 |
| Factorization, s | 12.38 | 9.96 (−20 %) | 8.98 (−27 %) | 3.33 | 2.78 (−17 %) | 2.41 (−27 %) |
| Analysis, s | 24.95 | 23.80 | 23.81 | 8.44 | 8.10 | 8.06 |
| Solve, s | 3.82 | 3.84 | 3.80 | 1.50 | 1.52 | 1.49 |
| Whole run (wall / baseline) | 1.000 | 0.934 | 0.918 | 1.000 | 0.963 | 0.934 |
| Peak device memory, MiB | 5,485 | 5,439 | 5,473 | 3,182 | 3,151 | 3,151 |
| Inertia (+, −), every factorization | | (44,646, 0) | (44,646, 0) | | (30,462, 0) | (30,462, 0) |

- **Symmetry.** Both matrices were checked on the device, with ‖A − Aᵀ‖_F / ‖A‖_F, at every new pattern and every 25th factorization. The largest value was 9.4e-17 (P2Prolapse, 172 matrices) and 9.3e-17 (Parametric_Mitral, 92 matrices), contact included. Both inputs ask for the symmetric form of the pressure load.
- **Same answer.** The Newton path was identical: same counts, largest displacement difference below 0.001 %.
- **Positive definite throughout.** Inertia read from `factorize()` showed no negative eigenvalues in any factorization of the 12 symmetric runs, and `npivots` was 0. So `PIVOT_NONE` ran here only on matrices where it is safe. That is a finding for these two inputs, not for valves in general: a slack chord or contact at its threshold may make the tangent indefinite.
- **The cap.** The factorization is only 15 to 21 % of these runs, so a 17 to 27 % faster factorization gives a 4 to 8 % faster run.
- **Memory.** Peak device memory falls by about 1 %, although the factors halve. We pass the full CSR with the `LOWER` view.

## Other observations

| Observation | P2Prolapse | Parametric_Mitral | Measured with |
| --- | --- | --- | --- |
| `MULTIBLOCK` factorization: `factorize()` returns with no error and the same `lu_nnz` as the default, but the first solve gives an unusable displacement | infinite | 1e121 | 3 of 3 runs each; cuDSS 0.8.0.10, P100 only; not tried on another GPU |
| `COLAMD` and `BTF_COLAMD` reorderings | not run | t = 0.0057 of 0.01 after 10 min (the default finishes in about 25 s) | 1 run each |
| `"cudss-padded"` (union pattern): analyses saved | 4 of 166 | 1 of 87 | 3 runs; peak memory 1.9 against 5.5 GiB and 1.4 against 3.2 GiB |
| Eight runs at once against one alone | +5.3 % wall | +11.7 % wall | 8 and 7 runs; GPU i pinned to 4 host threads spread over both sockets |

- **The analysis is the limit.** It is repeated because the contact pattern changes: the pairs that enter the matrix move from step to step. The union pattern avoids few analyses on these inputs and costs fill, so it is slower here.
- **The defaults are the best of what was tried.** No other setting helped. Threading, matching and `AMD` act through the analysis and slow it; `AMD` also makes the factorization 4.5 to 5 times slower.
