# Linear solve, nonlinear strategy and the first GPU runs

Template for discussion, November 29, 2026 (v0.5). Nothing here is settled.

**What changed from v0.3.** A profile of the closure of the open mitral input, what it led to in the contact code (the contact matrix sized to the pairs in hand, and a pair list with a margin so that the sparsity pattern stays), a faster ordering for the host sparse solve, and the ideas and questions that remain for the Warp and cuDSS teams. All in section 6 under "A changing pattern: the closure of the mitral valve, profiled".

**What changed from v0.2.** That version was design only. A first set of measurements on a GPU is now in section 6 ("First measurements"), with two direct solves added behind the existing call: a sparse LU on the host (`sparse`) and cuDSS on the device (`cudss`, optional). The rest of the note is as it was and has not yet been revised against these numbers. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Scope.** What the linear solve must become for shell models of application size, how the quasi-Newton and line search settings of the inputs attach, and what the first GPU measurements should answer. This is the area where a diagram is least sufficient: the choices depend on measurements, of which section 6 has the first.

## 1. Summary

- **This was the main technical risk on the path to the valve application.** The run path measured 470 to 990 conjugate gradient iterations per solve on a static shell patch of 1,863 quad4 elements. A direct solve has since carried the open mitral input through closure (section 6); iterative solves at that size are still unanswered.
- **Warp 1.19.0 has more than has been tried.** A factorized sparse approximate inverse preconditioner (`FSAI`) and three block-Jacobi variants are in `warp.optim.linear`. The solve wrapper of the run path passes `diag` only, which on a block matrix is scalar Jacobi (the diagonal entries of each block). The run path note calls it block-diagonal; the 3x3 block variants have not been tried.
- **The two applications are different problems.** The mitral input asks for a symmetric solve; the TPVR input asks for a non-symmetric one.
- **Dynamics should help, by an amount not yet known.** The mass term on the diagonal grows as 1/dt^2.
- **The adjoint may need a non-symmetric solve even when Newton's matrix is symmetric.** On a surface with free edges, such as a leaflet, the exact pressure tangent differs from FEBio's symmetrized form, so it is not expected to be symmetric there, and the adjoint must use it. To confirm by measurement.
- **Slack truss chordae can make the tangent indefinite**, which a preconditioner for positive definite matrices may not accept.
- **Proposal: one solver interface with a setup, a refit and a solve, and a ladder of methods behind it**, chosen by measurement.
- **A direct solver on the device is available outside Warp: cuDSS.** It was suggested in review. As we read its documentation, its transpose solve reuses the factors, which appears to be what the adjoint needs. Tried since: section 6 has the measurements, and section 4 is the reading of the documentation that preceded them.
- **A possible order of work, open to correction.** Keep the host direct solve for comparisons with FEBio. Measure Warp's `FSAI` and block Jacobi on suite problem `sh11`. Try cuDSS on the same case on a GPU, with the transpose solve. Then choose, with the Warp team's advice (section 8).

## 2. Choosing a method

```mermaid
flowchart TB
    K["Tangent, 3x3 blocks<br/>structural + contact"] --> ref{"Reference tier or<br/>small problem ?"}
    ref -- yes --> host["Sparse direct solve on the host<br/><i>built; what the comparisons use</i>"]
    ref -- no --> sym{"Symmetric ?"}

    sym -- "yes (mitral)" --> cg["CG or CR"]
    cg --> pre1{"Preconditioner"}
    pre1 --> d1["diag<br/><i>measured: 470 to 990 iterations</i>"]
    pre1 --> f1["FSAI, pattern reused,<br/>values refit each iteration<br/><i>run once, not studied</i>"]:::todo
    pre1 --> b1["block Jacobi"]:::todo

    sym -- "no (TPVR)" --> gm["GMRES or BiCGSTAB"]
    gm --> pre2["block Jacobi,<br/>or FSAI of the symmetric part"]:::todo

    f1 --> enough{"Iterations acceptable<br/>on the GPU ?"}
    b1 --> enough
    pre2 --> enough
    enough -- yes --> done["Use it"]
    enough -- no --> direct["Factorization on the device<br/>cuDSS, the default on a GPU<br/><i>built; what the valve closure uses (section 6)</i><br/>Newton's Kamino routines not tried"]

    classDef todo stroke-dasharray: 5 5
```

### Linear presets

A run names its linear solve as a whole with a linear preset, beside the physics preset (December 19, 2026; `analysis/choices.py`, `LINEAR_PRESETS`; row 14s of [deviations.md](deviations.md), A31 of [beyond_febio.md](beyond_febio.md)):

| Linear preset | `linear_solver` | `contact_pattern` | Factors, refinement | For |
| --- | --- | --- | --- | --- |
| `fp64` | "auto" (cuDSS on a GPU where installed, SciPy's LU on the CPU) | "pairs" | FP64, 0 | Results to report; runs on a CPU |
| `fp64-lazy` | "cudss-lazy" | "neighbours" | FP64, 0 | The same results, faster on a changing contact (section 6, "Lazy analysis and the neighbour pattern"); a GPU with cuDSS |
| `fp32-copy-fp64-refine` | "cudss-lazy" | "neighbours" | FP32, 1 | Exploration only ("FP32 factors" below) |
| `fp32-copy-fp64-auto` | "cudss-lazy" | "neighbours" | FP32, "auto" | Exploration only ("Automatic refinement" below): refined to 1e-6, FP64 factors for the rest of the run after a stall |

It is asked for by `--linear-preset NAME` or the run-file key `linear_preset`, and from Python by `expand(name)`, whose settings go where they belong: `contact_pattern` to `build_system`, the other three to `run`. A run without one runs as before: "auto", the pattern of its physics preset, FP64. Precedence: the physics preset < the linear preset < a setting given by itself (`--linear-solver`, `--contact-pattern`, `--factor-dtype`, `--refine`, or the run file's keys); within each, the command line over the run file. A precision given over a preset without a refinement takes its own (one step with FP32), so FP32 without refinement is still asked for by name. What does not fit is refused, not set aside: a cuDSS preset where cuDSS is not installed or the run is on a device that is not CUDA (the CPU), a preset beside `nonlinear="reuse"` (which solves with "cudss-reuse"), FP32 factors with a solver that is not cuDSS. Every run logs one line on its linear solve:

    linear preset: fp64-lazy → linear_solver "cudss-lazy", contact_pattern "neighbours", FP64 factors, refine 0 (overrides: none)
    linear solve: linear_solver "auto" ("cudss" in use), contact_pattern "pairs", FP64 factors, refine 0 (no linear preset)

"neighbours" is in a preset because the run and the adjoint gradient are those of "pairs": on case E3, within 1.5e-11 of the largest entry of each gradient array, on the CPU and with "cudss-lazy" (`tests/test_contact_pattern.py`, Gradients). The tools that measure (`tools/measure_newton.py`, `tools/time_applications.py`, the gradient sweep) take `--linear-preset` too and go through the same expansion.

## 3. The problems to solve

| | Mitral closure | TPVR (file 3599) |
| --- | --- | --- |
| Nodes | 7,442 (leaflet shell nodes and spring end points) | 65,011 |
| Unknowns before constraints | Up to about 44,650 (two 3-vectors per shell node) | At least 195,000 (one 3-vector per node, two on the tube nodes) |
| `symmetric_stiffness` on the solver | symmetric | non-symmetric |
| Quasi-Newton | BFGS, `max_ups` 10 | Broyden with `max_ups` 0, which reforms the stiffness every iteration. The paper describes it as full Newton |
| Line search | `lstol` 0.9, `lsiter` 5 | `lstol` 0.9 |
| `max_refs` | 15 | 50 |
| Time step | 1e-4 | 0.05, then 0.01 |
| What makes it hard | Thin shells; self-contact; a tangent scaled by `tangent_scale` | Stiff device against soft vessel; near-incompressible vessel; three contact interfaces |

FEBio solves these with a sparse direct solver. The verification note records that the TPVR and dilation models need a FEBio build with Pardiso, because FEBio's fallback solver does not support a non-symmetric stiffness.

## 4. What Warp 1.19.0 provides

Read from the installed package.

| Piece | What it is | Tried here |
| --- | --- | --- |
| `cg`, `cr` | Conjugate gradient and conjugate residual | `cg`, yes |
| `bicgstab`, `gmres` | For non-symmetric matrices | Yes, on small cases |
| `preconditioner(A, "diag")` | Scalar Jacobi. On a block matrix it inverts the diagonal entries of each diagonal block | Yes |
| `preconditioner(A, "block_jacobi_direct")`, `"block_jacobi_sequential"`, `"block_jacobi_tile"` | Block Jacobi: each diagonal block inverted or factorized whole | No |
| `FSAI`, or `preconditioner(A, "fsai")` | Adaptive factorized sparse approximate inverse of a symmetric positive definite block matrix, built row by row on the device. For `cg` and `cr`. `reuse_pattern` keeps the factor's supports and `update` refits the values; `defer_pattern` lets the first update run inside a captured CUDA graph | No |
| `aslinearoperator` | A sum of matrices as one operator | No |
| A sparse factorization | None in `warp.optim.linear` | |

`FSAI` fits the structure of the run path. The structural pattern is fixed, so the supports can be chosen once and refit as the values change, which is the same idea as the pattern map used for assembly.

Its documented preconditions are a symmetric positive definite matrix with both triangles stored. The Newton matrix of the mitral input is symmetric when FEBio's symmetrized pressure stiffness is used. Whether it stays positive definite through closure is not known. Three things work against it: contact, a scaled material tangent, and truss chordae in compression, whose geometric stiffness is negative across the axis ([trusses_and_springs.md](trusses_and_springs.md), decision C1). The mass term works for it.

### A direct solver on the device: cuDSS

Raised in review. When this section was written it had not been tried here; it has been since (section 6). cuDSS is NVIDIA's sparse direct solver for the GPU. It is a separate library from Warp, and Warp 1.19.0 does not call it; Python bindings are in `nvmath-python`. What follows is our reading of its documentation, not a result, and the people who suggested it know it far better than we do. Corrections are welcome.

| Point | What the documentation says | What it means here |
| --- | --- | --- |
| Phases | Analysis once per sparsity pattern, then factorization or refactorization, then solve | Fits `setup(pattern)`, `refit(values)`, `solve(b)` in section 5. The pattern is fixed in the run path, so analysis is done once. As the cuDSS team explains, refactorization does essentially the work of a factorization except with the `COLAMD` reorderings, and `DirectSolver.factorize()` always factors; with the default reordering nothing is lost |
| Transpose solve | `CUDSS_CONFIG_SOLVE_MODE` set to `CUDSS_SOLVE_MODE_TRANSPOSE` solves A^T x = b from the existing factors (added in cuDSS 1.0.0) | As we understand it, the adjoint solve of decision L5 would become two substitutions, with no second factorization |
| Where transpose is not supported | With a Schur complement, with the COLAMD reorderings, with non-uniform batches, and for Hermitian matrix types | None of these appears to be in the proposed path. To confirm for the reordering actually used |
| Solve sub-phases | Forward and backward substitution can be run separately | Not needed for the adjoint. Which combinations with the transpose mode are supported was not checked here, and the reviewer was not certain all are |

One point on which guidance would help. The adjoint needs the transpose of the exact tangent, and Newton may factor FEBio's tangent, which differs from it in the known cases (symmetrized pressure, `tangent_scale`, `mass damping`; [sensitivity.md](sensitivity.md), section 4). Where they are the same, Newton's last factorization serves the adjoint directly. Where they differ, we see two options: factorize the exact tangent once at the converged state, or use Newton's factors as the preconditioner of a Krylov solve with the exact transpose. There may be a better one.

## 5. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| Interface | `setup(pattern)`, `refit(values)`, `solve(b)` behind one name per method. Built so far: `factor(A, method)` and `back_solve(b)`, with the analysis inside `factor` where the pattern is new (section 6) | Separates what is done once per pattern from what is done per iteration. A direct factorization and `FSAI` both have that split |
| Symmetry | The method is chosen from the solver's `symmetric_stiffness` setting, which today is read and ignored | FEBio uses the setting to choose matrix storage. Here it would choose between CG and GMRES |
| Contact | Start with the summed matrix. Measure the preconditioner built from the structural matrix alone against one built from the sum | The first is reusable across pair changes; the second is more accurate |
| Reference tier | Keep the host direct solve for comparisons with FEBio | Removes the linear solver from the list of reasons a result differs |
| Precision | Double throughout for now | The materials note showed single precision is not adequate for stiff parts at small strain. A single-precision preconditioner (`factor_dtype`) is an option `FSAI` offers |

**Quasi-Newton and line search.** Both attach inside `solve_step` and change nothing outside it.

| Setting | FEBio | Here | Proposal |
| --- | --- | --- | --- |
| `qn_method` BFGS, Broyden | Keeps the factored matrix and applies quasi-Newton updates for up to `max_ups` iterations, then reforms | The same by default (`nonlinear="input"`): FEBio's BFGS, Broyden, full Newton and modified Newton with FEBio's reformation rules. With `nonlinear="newton"`: full Newton, the tangent reformed every iteration, whatever the input asks | BFGS and Broyden built November 28 (section 6, "FEBio's quasi-Newton strategy"). With an iterative solver, reusing a matrix saves assembly but not the solve, so the benefit is smaller than in FEBio |
| `lstol`, `lsmin`, `lsiter`, `ls_check_jacobians` | Line search on the increment | FEBio's line search, as written in `FELineSearch::DoLineSearch` (`solvers/nonlinear/newton.py`, `line_search`), on by default with FEBio's defaults | Built November 28. One `update` and `residual` per trial. Suite `sh56` and `sh58` take FEBio's iteration counts exactly with it, and `di03` and `sh06` run only with it |

With full Newton where the input asks for BFGS (`nonlinear="newton"`), results agree with FEBio's but step sequences under the automatic time stepper can differ, as the run path note recorded; with the default, `nonlinear="input"`, the step sequence follows FEBio's (observed equal on the suite and small problems of section 6; on the mitral closure the counts are of the same order and not the same).

## 6. Initial explorations

| Explored | Result | Where |
| --- | --- | --- |
| CG with the `diag` preconditioner on a static shell patch of 1,863 quad4 elements | 470 to 990 iterations per solve. The patch came from the pilot phase; new measurements use the suite's `sh11` | Run path note |
| CG, BiCGSTAB and GMRES on four small inputs | Agree with the direct solve to 4e-11 | Run path note |
| Full Newton against FEBio's BFGS on a two-material case | Same solution to 2e-9, different iteration counts | Run path note |
| What Warp 1.19.0 offers beyond what was used | `FSAI`, three block-Jacobi variants (section 4) | The installed package |
| Newton's Kamino factorizations | Located, not tried | Run path note |
| cuDSS, with its transpose solve | Tried, rows below; the transpose solve through a wrapper of our own | Section 4, [cudss_needs.md](cudss_needs.md) |
| Any preconditioner other than `diag`; any dynamic solve | `FSAI` run once on a plate and dynamic solves measured, rows below; no study of preconditioners | |
| A GPU run | The reference cases run on a GPU with the same results (run path, section 8); CG was 5 to 8 times faster there on these very small models. Of the measurements planned in section 8, those on cuDSS and on the mitral closure are done (below) | |

### First measurements

November 27, 2026, on a Quadro RTX 8000 (`cuda:0`), Warp 1.19.0, double precision. Single runs; whole-run wall times, which include assembly and the Newton loop. cuDSS 0.8.0 through nvmath-python 1.0.1, installed in a separate environment (it is not a dependency of this package).

| Model | Unknowns | Dense host solve (`direct`) | Warp CG, diagonal preconditioner (`cg`) | Sparse LU on the host (`sparse`) | cuDSS (`cudss`) |
| --- | --- | --- | --- | --- | --- |
| Static patch, 1863 quad4 shells on four chord springs, 53 solves | 11,604 | 4.5 min | 20 s, 565 iterations per solve on average | 21 s | 1.9 s |
| The same patch, dynamic, 50 solves | 11,604 | not run | 18 s, 567 iterations per solve | not run | 1.7 s |
| The open mitral input with its contact removed, dynamic, 200 steps, 800 solves | 44,646 | not run | 380 s | not run | 24 s |

- The four methods give the same result: displacements of the static patch agree to 3e-13 between `cg`, `sparse` and `cudss`.
- The mass term of a dynamic step did not lower the CG iteration count on the patch at these step sizes.
- For reference, FEBio 4.13.0 (the provisional build without MKL, skyline solver) took 89 s on the static patch on this machine's CPU. That is not a comparison of codes: a release build with Pardiso would be much faster.
- On a thin plate of hex8 elements standing in for a shell, cuDSS needed 0.9 s once for the analysis and 0.1 to 0.2 s per factorization at 150,000 unknowns, where CG with the diagonal preconditioner took 20,000 iterations and Warp's `FSAI` 6,500. On a compact solid of a million unknowns the factorization took 42 to 82 s and 26 to 37 GiB, where CG took 2.2 s. So, as far as these runs show, a direct solve suits shell-like models and Krylov methods suit large solids.
- cuDSS with the `GENERAL` type solved an indefinite matrix and a singular one (six rigid modes, reported as six pivots) without an error; with the `SPD` type it returned NaN on an indefinite matrix without raising. The template therefore uses `GENERAL` and checks the result.
- The transpose solve from the same factors exists in cuDSS 1.0 (`CUDSS_CONFIG_SOLVE_MODE`) and is not an argument of nvmath-python's `DirectSolver`; the cuDSS team confirms that setting it through the bindings' configuration, as this package sets its other settings, is a correct route, except with the Schur complement or the `COLAMD` reorderings. Through a small wrapper it took 6 ms at 108,000 unknowns. The adjoint uses it since December 20, 2026 ("The transpose solve in the adjoint", below). The Warp team pointed us to this solve mode ([`cudssSolveMode_t`](https://docs.nvidia.com/cuda/cudss/latest/types.html#c.cudssSolveMode_t)) as the one commonly used for automatic differentiation, and passed on from the cuDSS developers that finer-grained support for it could be considered for their API if this work needs it. So the adjoint solve of decision L5 has a route on released software, and what we would ask for, if anything, should come out of the measurements.
- Warp 1.19, its 1.20 release branch and its main branch have no sparse direct solver or algebraic multigrid, as far as we could tell.

`direct` is the sparse LU of SciPy at every size, and there is no dense solve ("No dense solve in a run", below). A solve that fails numerically is a failed step, which the time stepper cuts; a method that is not installed is reported as such and not retried.

The line search is now built, as FEBio's. Before it, suite `sh58` (shells, dynamic, full Newton in FEBio) followed FEBio's step sizes and iteration counts for 14 steps and left its path where FEBio's line search first shortens a step, ending 2 percent away; with it, `sh58` takes FEBio's 105 steps and 434 or 435 iterations, depending on the machine, against FEBio's 435, and ends within 2e-6 ([dynamics.md](dynamics.md), section 6). On a GPU the count was 430 to 437 over 50 runs, and 429 to 447 over 400 more on December 1, 2026, with the final norm up to 1.2e-4 from FEBio's: over 105 steps the convergence test and the line search are sensitive to the order in which sums are rounded ("Repeatability from run to run", below, has the distribution). With it, and with FEBio's default for neighbor exclusion in contact, the open mitral input runs to the end in a first experiment ([contact_in_run.md](contact_in_run.md)). FEBio's quasi-Newton strategies are built since (section 6): with `nonlinear="newton"` the iteration counts of inputs that ask for them differ from FEBio's, and with them the automatic step sizes; with `nonlinear="input"`, the default, they follow FEBio's.

How `cudss` is wired, in `solvers/linear/cudss.py`: cuDSS takes scalar CSR and has no block input, so the BSR pattern is converted once on the device into scalar CSR index arrays and a gather map; each solve gathers the new values, factors and solves; the analysis is reused while the pattern stays. The Warp arrays are viewed by CuPy without a copy.

### A changing pattern: the closure of the mitral valve, profiled

November 28, 2026. The open mitral input with the smooth contact tier (44,646 unknowns; 248 steps, 857 Newton iterations, 963 linear solves), a Quadro RTX 8000, the `cudss` solve, double precision. Times are from single runs with synchronized timers around the calls, so they are a little above an unprofiled run.

Where the time went before any change (151 s):

| Part | Time | Share | Per call |
| --- | --- | --- | --- |
| Building the contact matrix | 50 s | 33 percent | 52 ms |
| cuDSS analysis, repeated whenever the pattern of the matrix differed from the last one: 401 times in 963 solves | 47 s | 31 percent | 118 ms |
| cuDSS factorization and solve | 38 s | 25 percent | 39 ms |
| Everything else: material update, residual, structural tangent, pair search (2 ms per call) | 16 s | 11 percent | |

Two changes in the contact code followed, neither of which changes a result.

**The contact matrix sized to the pairs in hand.** The kernels that turn pair blocks into matrix triplets were launched over the capacity of the pair buffer (48 pairs per contact point, here 1.4 million slots) and returned early beyond the pair count, a habit kept from the contact draft so that the Newton body could be captured in a CUDA graph. Each point pair of two quad facets gives 64 matrix blocks, so the triplet buffers were sized for 88 million blocks (several GB) for about 3,000 pairs. A run reads the pair count back in any case, so the launches and the buffers now follow it. The contact matrix went from 52 ms to 0.8 ms per call.

**A margin on the pair list.** The pattern of the contact matrix followed the pairs within `R_out`, which change at most iterates near closure, and each change cost an analysis. The pair list of the smooth tier now holds the pairs within `R_out` plus a margin, and is kept as long as no contact point has moved farther than half the margin since it was built (a neighbor list with a margin, as in molecular dynamics: Verlet L. Computer "experiments" on classical fluids. I. Thermodynamical properties of Lennard-Jones molecules. Phys Rev 1967;159:98-103. doi:10.1103/PhysRev.159.98). The added pairs are beyond `R_out` and contribute nothing, and their zero blocks are kept in the matrix, so the pattern is that of the list. It needs a selection that does not depend on the solution, which the smooth tier has and FEBio's normal test `w_tol` does not; FEBio's form of the law is unchanged.

| Margin, in `R_out` | Pairs in the final list (3,249 within `R_out`) | Lists built / kept | Analyses | Factor and solve, per call | Whole run |
| --- | --- | --- | --- | --- | --- |
| 0 | 3,249 | 1,214 / 0 | 401 | 36 ms | 118 s |
| 0.05 | 4,799 | 377 / 837 | 315 | 35 ms | 86 s |
| 0.1 | 6,576 | 295 / 919 | 249 | 36 ms | 80 s |
| **0.2** | 10,956 | 226 / 988 | 192 | 38 ms | **77 s** |
| 0.3 | 16,994 | 191 / 1,023 | 181 | 41 ms | 80 s |
| 0.5 | 42,461 | 161 / 1,053 | 161 | 68 ms | 113 s |

All six runs take the same 857 iterations and end with the same contact area, energy, pair count and largest displacement to the digits printed. A larger margin spares analyses and fills the matrix; 0.2 `R_out` is the setting (`contact/in_run.py`, `SMOOTH_SKIN`). The run that took 134 to 151 s takes 77 s. What is left is the linear solve: 36 s of factorization and solve, 23 s of analysis (192 times 120 ms), and 18 s for everything else.

**The same for FEBio's form of the law, as an option.** The normal test `w_tol` selects pairs by the state, so a kept list cannot contain it. With a margin the test is therefore taken out of the selection and applied when the pairs are evaluated, through one flag per pair written at every update (`contact/search.py`); the pairs that act are the same, and energy, force and tangent agree with the plain selection to 1e-12 on a test case. The setting is `FEBIO_SKIN` in `contact/in_run.py`, zero by default, so FEBio's form runs as before unless asked. On the open mitral input with FEBio's form: without the margin 286 steps, 1,252 iterations, 1,643 analyses in 2,468 solves, 299 s (462 s before the contact matrix followed the pair count); with a margin of 0.2 `R_out` the same steps, iterations and end state, 246 analyses, 249 s. The gain is smaller than for the smooth tier because the list then also holds the pairs within one leaflet that the normal test rejects (28,301 pairs against 3,420 that act), which fills the matrix: 63 ms per factorization and solve against 35. With it switched on, the comparisons with FEBio still pass, suite `co62` with its 85 iterations included.

**The host sparse solve.** SuperLU's default column ordering (COLAMD) is meant for unsymmetric patterns. A tangent has a symmetric pattern, and the minimum degree ordering of A + A^T gives a quarter of the fill: one solve of the mitral matrix takes 0.73 s in place of 9.6 s, with the same solution to 1e-14. That is now the ordering of `sparse` (first measured in the FINESSE exploration on a similar matrix).

**The dense host solve, and a machine with many cores.** `direct` used a dense solve up to 3,000 unknowns. NumPy's BLAS starts a thread per core for it, and on a 28-core workstation with no thread limit set and other work running, a run of the fold case (456 unknowns) that takes 2 s with `OMP_NUM_THREADS=4` took more than 120 s, with 1,900 s of processor time. A first run by a new user would look hung. The sparse LU solves the same systems in 1.3 s without any limit set, so `direct` now uses it at every size where SciPy is installed; every comparison with FEBio in the tests passes unchanged. The dense solve remained for machines without SciPy until December 1, 2026 (next paragraph).

**No dense solve in a run** (December 1, 2026, at the request of Steve Maas). Where SciPy was not installed, `direct` solved with the dense matrix and did not say so. A dense matrix of N unknowns takes 8 N^2 bytes, 59 GB at 86,000 unknowns before LAPACK's copy, and a model of that size nearly exhausted a machine with 128 GB. The dense solve is removed from `solve` and `factor`, and from the older static path (`analysis/static.py`), whose `direct` was dense at every size and is now the same sparse LU. What happens without SciPy:

| Asked for | Without SciPy |
| --- | --- |
| `"direct"`, `"sparse"` | `SolverUnavailable` (an `ImportError`), whose text says to install SciPy or to choose `"cudss"` or an iterative method. Not a `SolveError`, so the time stepper does not retry it |
| `"cudss"` and its variants, `"cg"`, `"bicgstab"`, `"gmres"` | As before: they do not use SciPy |

The error comes before anything is solved: `run` and `equilibrate` call `check_linear_solver(system, linear_solver)` when they start, which also reports a cuDSS method whose packages are missing. A system is already built by then, because `build_system` does not take the linear solver. A caller that wants the answer before building asks `check_linear_solver(None, linear_solver, nonlinear)` (`analysis/steps.py`) or `warp_linear.check_available(method)`; `tools/measure_newton.py`, `tools/check_tangent.py`, `tools/suite_scoreboard.py` and `tools/compare_with_febio.py` do. SciPy is now in the `warp` extra, so an environment that can run a model has it unless it was put together by hand. `dense(A)` remains in both modules for the tests, which compare matrices of a few hundred unknowns with it and with `numpy.linalg.solve`; no solver calls it.

**The default method, and cuDSS as part of a GPU install** (December 1, 2026). cuDSS was optional and outside the project's environment, and the default of a run was `"direct"` on every device. In practice every run of a valve model on a GPU used cuDSS, and a GPU run without it spent its time in a sparse LU on one CPU core (the `Parametric_Mitral` comparison: 18 minutes against 2.5). Two changes make the practical setup the default one.

| | |
| --- | --- |
| The `gpu` extra | `pip install "febio_warp[gpu]"` or `uv sync --extra gpu`: the `warp` extra, and nvmath-python, CuPy and cuDSS at the exact versions `cudss.py` was written against (it uses two things of nvmath-python that are not documented). In `uv.lock`, so the GPU environment is recorded like the CPU one. The base install stays NumPy only and the `warp` extra stays free of CUDA libraries, for the CPU, CI and macOS |
| `"auto"`, the default of `run`, `equilibrate`, `solve`, `factor` and the sensitivity calls | `warp_linear.resolve(method, device)`: `"cudss"` on a CUDA device where nvmath-python and CuPy are installed, `"direct"` otherwise. On a CUDA device without them it is `"direct"` with a `SlowSolverWarning`, once per process, that says what to install; `run` prints the method chosen |

A method asked for by name is never replaced, so `"direct"` on a GPU still means the host solve and `"cudss"` without its packages still stops the run. `"auto"` picks plain `"cudss"`, not the padded or reuse variants, which pay only on patterns that change often. Results on a GPU with the default now come from cuDSS, whose factorization is not deterministic to the last digits unless asked (`cudss.DETERMINISTIC`); the tests hold with their tolerances. Two extras, one per major version of CUDA, of which an environment takes one (`[tool.uv] conflicts` in `pyproject.toml`). Since December 13, 2026, `gpu` is the baseline with the CUDA 13 libraries (driver 580 or later), and `gpu-cu12` has the same packages at the same versions for CUDA 12, for an older driver or card ([compatibility](../compatibility.md)); before that date `gpu` had the CUDA 12 libraries and the CUDA 13 ones were `gpu-cu13`. The code does not depend on which: the cuDSS tests and the valve closure pass with either (December 1, 2026, one Quadro RTX 8000, driver 580.82). The comprehensive tier is run with `gpu`.

**Ideas not built, in the order they seem worth trying.**

| # | Idea | What it would save | What it needs |
| --- | --- | --- | --- |
| 1 | Refill, do not reassemble. While the pair list stays, its triplets land in the same places, so the sort that builds the contact matrix is needed once per list and each iteration writes values through a map, as the structural matrix already does | Most of the 6 ms per call that the sum of the two matrices and the contact matrix now take | `bsr_set_from_triplets(..., build_mapping=True)` and `bsr_set_from_mapped_values` of Warp 1.19 per list. No new Warp feature |
| 2 | One merged pattern per list. Merge the structural pattern and the pattern of the list once, keep an index map for each, and fill the sum by index | The copy and `bsr_axpy` at every solve, and the comparison of patterns before every cuDSS call | A merge of two block patterns with maps back to both; a few kernels here, or a Warp call if one exists |
| 3 | The symmetric factorization. Newton's matrix is symmetric here (the smooth contact tangent, the mass, the exact damping, FEBio's symmetrized pressure stiffness). cuDSS's `SYMMETRIC` type takes one triangle | Perhaps half of the 36 s of factorization; not measured | One triangle of the matrix handed to cuDSS; a check that the matrix is symmetric; the general type kept for the adjoint, whose matrix is not |
| 4 | Fewer analyses still. The pattern could be that of all pairs that came within the margin since the start of the time step, or the analysis could be kept across lists that differ in a few pairs | Part of the 23 s of analysis | Idea 2; and question (b) below |
| 5 | The transpose solve for the reverse sweep | Expected: most of the 46 s of the reverse sweep ([sensitivity.md](sensitivity.md)). Measured since: nothing on this sweep, whose analyses come from the contact pattern and whose every state has its own tangent to factor | cuDSS 1.0's transpose solve mode, set through the bindings' configuration on the pinned nvmath-python; built December 20, 2026 ("The transpose solve in the adjoint", section 6) |
| 6 | No matrix at all. The contact tangent exists as a matrix-free action (`hessian_matvec`), and an iterative solver could take the structural matrix and that action as one operator | The contact matrix, the sum and the analysis | A preconditioner that works for thin shells, which is the open question of this note (decision L2). Not before that |

### A pattern that only grows, and factors reused across solves

`solvers/linear/cudss_reuse.py`, three methods beside `"cudss"`; optional in the same way (nvmath-python, CuPy, a CUDA device). Tests: `tests/test_cudss_reuse.py`.

| Method | What it does | What it saves |
| --- | --- | --- |
| `"cudss-padded"` | Keeps the union of every block pattern it has been given. A matrix whose blocks lie in the union is scattered into it, zeros elsewhere, and only factored. The analysis is repeated only when a block appears that was never seen | Analyses, when contact pairs come and go between patterns already seen |
| `"cudss-reuse"` | The same pattern, and the factors of an earlier matrix as the preconditioner of GMRES on the device with the current matrix. When GMRES needs more than `MAX_INNER` iterations (12), or the previous reused solve needed more than `STALE` (6), the current matrix is factored | Factorizations. Newton's direction is that of the exact tangent, to the tolerance of the Krylov solve (`RTOL`, 1e-10), so the iteration counts of the run do not change |
| `"cudss-lazy"` | Keeps the analysis while every block outside its pattern is zero, scattering the blocks inside; analyses again, on the matrix's own pattern (not a union), as soon as a block outside is not zero. The matrix factored is the matrix given, to the last bit (the result agrees with `"cudss"` to rounding, since another pattern orders the factorization differently) | Analyses, when the pattern changes by blocks that are zero: contact pairs listed but not pressing. Exact (below) |

FEBio does the corresponding thing with one matrix profile and a quasi-Newton update between reformations. Nothing here enters a gradient: the adjoint is solved with the exact tangent of the converged state.

Measured with `"cudss-reuse"` on the three shape-enforcement inputs of FEBio model repository project 137 with a capped time step (1,000 steps; one Quadro RTX 8000), against FEBio 4.13.0 with MKL Pardiso on 8 threads of the same machine (14 cores). Single runs.

| Input | Solves | Analyses | Factorizations | Reused | Run, FEBio's contact form | Run, smooth form | FEBio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HLHS | 2,612 | 545 | 733 | 1,879 | 194 s | 159 s | 573 s |
| Mitral | 2,637 | 786 | 1,092 | 1,545 | 769 s | 628 s | 2,862 s |
| CAVC | 3,312 | 633 | 977 | 2,335 | 693 s | 631 s | 3,310 s |

The counts are of the run with FEBio's contact form. The pattern still changes often on these inputs, since new blocks keep appearing as the leaflets close, and an analysis at the mitral size costs about 290 ms: analysis is a third of the cuDSS time that remains. When these were measured the inputs needed terms that were not yet on `main` (a sliding interface against a rigid target); they are now ([shape_enforcement.md](shape_enforcement.md)). The inputs themselves are public and are not stored in the repository; the tests use the generated contact cases.

Tried and left off: adding the blocks between structural neighbours of a new block to the union (`PAD_NEIGHBOURS`). On HLHS it cut the analyses from 129 to 83 and made the union 2.5 times larger and the run slower. Two limits to keep in view. The union never shrinks, so a long run through many contact configurations pays fill for patterns it has left. And in a reverse sweep the transposed matrix would be preconditioned by factors of the untransposed one, which is correct but will usually fall back to a factorization; the adjoint does not use these methods today. One practical point: CuPy's memory pool is emptied before each analysis, without which cuDSS ran out of device memory at the mitral size.

### Lazy analysis and the neighbour pattern

Two options that change nothing in what is solved, only how often cuDSS analyses. Both are off unless a run asks for them, and neither is in a preset.

- **`"cudss-lazy"`** (`LazyCudssSolver`, above). A contact term hands the solver a pattern that often differs from the last only by zero blocks: pairs in the list that do not press. Leaving those out is exact; a nonzero block outside the pattern is never left out, it forces a new analysis. The new pattern is the matrix's own, so the factors do not grow with the history of the contact as the union of `"cudss-padded"` does. Counters: `STATS["lazy_kept"]` and `STATS["lazy_reanalysed"]`.
- **`contact_pattern="neighbours"`** (a run choice, `contact/pattern.py`; both forms of the edge-to-surface sliding contact). The pattern of the pairs changes whenever a point moves onto the next facet, pressing or not. With this value a pressing point also carries zero blocks over the nodes of the facets around its facet, so a slide to the next facet stays inside the pattern; and the blocks of points more than a mean facet edge clear of the surface, which are zero, are left out. The values are the same. A point taken as far that has a nonzero block keeps its blocks, and the run says so once (a warning; `pattern.STATS["kept_nonzero_far"]`). The pattern is made on the device; the table of facet neighbours, once, on the host. With a solver other than `"cudss-lazy"` the added zeros only add fill, and the run log says so.

Measured with the same policies applied as patches before they were in the library, on a Tesla P100 (cuDSS 0.8.0.10 through nvmath-python 1.0.1), against `"cudss"` in the same batch. Every row has the steps and iterations of `"cudss"`, and the end state to 1e-8 or better.

| Input | `"cudss"` | Lazy | Lazy + neighbours |
| --- | --- | --- | --- |
| Valve closure, smooth contact (`P2Prolapse_Mitral` of project 134 and `Parametric_Mitral` of project 153; also on a Quadro RTX 8000) | 1 | 0.76 to 0.87 | (no edge contact) |
| TPVR baseline (project 152), 30 time steps of step 2 from a converged state | 254.8 s | 0.60 | 94.0 s (0.37) |
| TPVR baseline, the whole run | 2,034 s, 1,088 analyses | | 880 s (0.43), 99 analyses |
| TPVR baseline, frame remeshed at 0.5 and 0.25 mm with the closest-point edge contact | 1,187 and 1,232 s | | 0.40 and 0.48 |

What remains on the TPVR run with both: the factorization (about half of the run), and the analyses that are left (a median of 10 to 16 nonzero blocks outside the pattern, out of about 1.2 million). Settings that change the model (the time step, a prescribed crimp, the density of the frame) are not options of the solver and are not recommended here.

**Questions these raise for the Warp and cuDSS teams.** Collected so that they can be asked together. A summary written for those teams, with the cuDSS counts of a closure and of a reverse sweep and the commands to repeat them, is in [cudss_needs.md](cudss_needs.md).

- (a) **Warp, incremental assembly.** Is there, or is there planned, a way to add or remove a few blocks of a `BsrMatrix` without a full sort of all triplets, or to sum two block matrices of fixed patterns through a map computed once? `bsr_set_from_triplets` on the development branch has a `topology` argument (`"masked"`, `"padded"`) that looks related; we have not tried it, and 1.19.0 is what is installed here.
- (b) **cuDSS, a changing pattern.** No part of an analysis can be reused when a pattern changes: the cuDSS team's answer to request 1 of [open_questions.md](open_questions.md) is that a pattern change needs a new analysis, since one new nonzero can change the fill globally. The approach they recommend is the one used here: a pattern that is a superset, with explicit zeros in the blocks likely to become nonzero, which trades analyses for fill, memory and factorization time, and pays when those blocks are known early and are few beside the first nonzeros.
- (c) **cuDSS through nvmath-python, the transpose solve.** The solve mode for the transpose on existing factors is in cuDSS 1.0; the cuDSS team confirms that setting `CUDSS_CONFIG_SOLVE_MODE` through the bindings is a correct route on the pinned versions, except with the Schur complement or the `COLAMD` reorderings. Built December 20, 2026, and used by the reverse sweep at every step; it did not change the sweep's analyses or its time on this closure ("The transpose solve in the adjoint").
- (d) **Warp, double precision in mesh and BVH queries.** `wp.HashGrid` takes `float64`; `wp.Mesh` and `wp.Bvh` take single precision only, as far as we could tell in 1.19.0 and on the development branch. A contact search on facets (point to triangle, edge to edge) in double precision would have to be written here. Is double precision planned for those queries?
- (e) **Warp or Newton, a step bound that prevents pass-through.** Newton's cloth solver bounds each vertex's displacement per iteration in place of continuous collision detection. Is that, or a continuous collision query, planned in a form another solver could call, in double precision?

### CuPy's pool and a pattern that changes size

`"cudss"` makes a new analysis whenever the block pattern changes, and its arrays are allocated through CuPy, whose default pool keeps every freed block for reuse. A pattern of a new size often cannot reuse the blocks of the one before, so the pool keeps them. On the TPVR baseline of FEBio model repository project 152 (form B, one P100 of 16 GB), the number of nonzeros rose and fell from one reformation to the next in step 2, from 1.11 to 1.21 million. From about the 120th reformation the pool grew by 93 MiB per reformation on average, to 11,939 MiB with 432 MiB in use at the 234th, and a Warp allocation of the assembly ran out of memory. The method `"cudss-padded"` already empties the pool before each analysis (above); `"cudss"` did not.

The cuDSS team's reading of the cause: cuDSS allocates by plain `cudaMalloc`, while CuPy's pool keeps the blocks it frees. cuDSS accepts a device memory handler, and nvmath-python has one on the stream-ordered pool that Warp also allocates from, so all three could share one pool; not adopted. So the solver of a replaced pattern now frees its analysis and drops its arrays, and CuPy's pool of its device is emptied then (`CudssSolver.close` in `solvers/linear/cudss.py`). Measured on 22 reformations of the baseline, single runs: a reformation took 1.63 s against 1.55 s, about 5 percent; over 300 reformations the device peak was 4,760 MiB, where without it the card was full. Two alternatives measured and not taken: CuPy's asynchronous pool (`cupy.cuda.MemoryAsyncPool`, under 1 percent) changes the allocator for everything else that uses CuPy in the process; a limit of 2 GiB on the pool (about 2 percent) needs a size that suits every input. Neither the cost nor the fault arises while the pattern stays. Test: `test_a_new_pattern_frees_the_old_analysis` in `tests/test_cudss_reuse.py`.

### Factor and back-substitute as two calls

`solve(A, b, method)` is now also available in FEBio's two parts (`LinearSolver::Factor` and `BackSolve`): `factor(A, method)` returns an object with `back_solve(b)`, for any number of right-hand sides (`solvers/linear/warp_linear.py`). It is what a quasi-Newton strategy needs, which solves many right-hand sides with the factors of one tangent. Built November 28; tests in `tests/test_linear_solvers.py` and, for cuDSS, `tests/test_cudss_reuse.py`.

| Method | `factor` | `back_solve` |
| --- | --- | --- |
| `"direct"`, `"sparse"` | The sparse LU on the host (SciPy). Without SciPy: `SolverUnavailable` | Forward and back substitution on the host |
| `"cudss"` | The analysis if the pattern differs from the last one, then the numeric factorization (`CudssSolver.factor`) | cuDSS's solve phase on the device (`CudssSolver.back_solve`) |
| `"cudss-padded"`, `"cudss-reuse"` | The matrix scattered into the union pattern and factored there (`PaddedCudssSolver.factor`). The Krylov reuse of older factors belongs to `solve` and has no part here, where the caller decides when to factor | The same solve phase |
| `"cg"`, `"bicgstab"`, `"gmres"` | No factors: a copy of the matrix and its diagonal preconditioner are kept | The Krylov solve, as FEBio's iterative solvers do in `BackSolve` |

A cuDSS solver holds the factors of one matrix at a time, per device and size of system, and per setting it was made with (`cudss.settings_key()`: the matching, the deterministic mode, the precision of the factors and the refinement, the last entries of the cache's key), so that a solver made with another of these is not handed out (`cudss_reuse.REORDERING` and `HOST_THREADS` are not in the key: a change of them takes `reset()`). A new solver drops those of its device and size kept under other settings, unless a run still in progress made them (`cudss.evict_other_settings`, December 20, 2026): so an FP64 solve after an FP32 run, such as a gradient after an exploration run, does not hold a second analysis and set of factors of one size on the card, while runs of one setting in a row keep their analysis. Factors that a later factorization on the same solver has replaced refuse a `back_solve`, so a caller cannot use them by mistake. A solver whose factorization or solve fails is dropped from the cache and freed (`cudss.discard`, in both cuDSS modules), so the next call makes a new one with an analysis of its own: with the matching on (AUTO, cuDSS 1.0's default) cuDSS's analysis reads the values of the matrix, not only its pattern, and one made on a singular matrix was measured to return a non-finite solution for every later regular matrix of the same pattern, which a new solver solved to round-off (December 18, R11 of [restart.md](restart.md), section 13; `tests/test_cudss_failure.py`). Measured on that one 12 x 12 matrix: the analysis's matching (cuDSS's default, AUTO) gives the rows of an exactly zero block row infinite scale factors, which the plan keeps; the same rows scaled by 1e-4 to 1e-300 leave the plan as on the regular matrix, and with the matching off (`MatchingAlg.NONE`) the plan on the singular matrix serves the regular one. Until December 2026, since cuDSS can also return a finite, wrong solution for a singular matrix, so that the attempt fails in Newton and not in the solver, `solve_step` dropped every cuDSS solver of the system's size when an attempt failed, whatever failed: one analysis more per failed attempt. With the matching off (the settings pinned, below) the plan made on a singular matrix serves the regular ones of its pattern, so a failed attempt now keeps the solvers; the guard (below) catches the wrong solution of a singular matrix, and a failed factorization or solve still drops its own solver. Measured for `"cudss"` (cuDSS 1.0.0, Quadro RTX 8000, alone on the card, the `febio_warp` preset, three runs each; not measured for the padded, lazy and reused solvers, which also keep their pattern and, for `"cudss-reuse"`, their factors for the Krylov solve over a failed attempt): Dilation_Mitral went from 396 analyses to 147 and from 74.4 to 56.1 s, Parametric_Mitral from 113 to 87 analyses and 18.2 to 17.2 s, P2Prolapse_Mitral from 210 to 166 and 44.6 to 42.5 s, every other count and the end state as before; on the 21 small inputs that retry, two runs each, 680 and 682 analyses became 395 and 396, 20 of the 21 with every count as before and `sa_mc_clip_c` varying from run to run in both. `tests/test_cudss_failure.py` holds it: the singular matrix analysed and factored, then the regular one solved on that analysis (one analysis, the host solution; with the matching AUTO it fails), two regular matrices of one pattern in turn on one solver (each as a new solver gives it), and a retry in Newton that keeps the analysis. `warp_linear.drop_cudss_solvers` drops the solvers of one device and size, for a reference that starts its linear solver anew. `warp_linear.STATS` counts factorizations and back-solves and the seconds in each (on CUDA after a wait for the device).

**Every direct back-solve is tested (December 19, 2026).** A cuDSS solution x of M x = b, with M the matrix whose factors the solver holds, is used only if every row passes the componentwise backward error test of Oettli and Prager, |M x - b|_i <= 1e-6 (|M| |x| + |b|)_i (`cudss.check`, `ROWWISE_TOL`); a non-finite residual or bound fails, so NaN and infinity fail. A finite solution with a row above 1e-9 (`NEAR_TOL`), failing or a near miss, is refined once on the same factors, x += M^-1 (b - M x), all columns of the call at once, and tested again; a solution that still fails, or one that is not finite (never refined), raises `CudssNumericalError`, which drops the solver as any failed solve does, and Newton cuts the step. Why the refinement: LU is backward stable normwise, not row by row, and on badly scaled rows a correct solution can fail. The beam tests do: rows with b_i = 0 and a bound 1e-32 to 1e-29 of the largest gave row-wise errors up to 3.6e-4 from cuDSS and up to 7.2e-4 from SciPy's SuperLU on the same systems, every solution within 1e-12 of SciPy's, and one step of refinement in working precision, which makes the solve row-wise stable (Skeel, Math. Comp. 35, 1980; Higham, chapter 12), gave 2e-16. A zero row with b_i not zero stays at 1.0. FEBio's Pardiso allows one step of refinement too (`m_iparm[7] = 1`, NumCore/PardisoSolver.cpp, FEBio 4.13). It runs in both cuDSS modules on every path that substitutes with the held factors: `back_solve`, `back_solve_many` and `cudss.solve_columns` (per column, so the forward sensitivities and the adjoint are covered), the direct branch of `PaddedCudssSolver.solve`, and each substitution inside the Krylov solve of "cudss-reuse". It replaces the test for finiteness, and so the one read to the host each back-solve made: one Warp kernel over (row, column) of the CSR matrix forms the residual, the bound and the row sums in one pass, and a count of failing rows decides. Why row by row: with cuDSS's matching off, a matrix with an exactly zero row comes back finite, with a normwise backward error of 1e-13, like a healthy solve, and a row-wise one of 1.0; with the matching on (cuDSS 1.0's default) such matrices came back non-finite in 22 of 46 singular solves of the cuDSS failure and truss tests, and finite with row-wise error 1.0 in the other 24, which the test for finiteness let through, and nothing later checks a sensitivity or adjoint solve. Healthy solves measured (cuDSS 1.0.0, Quadro RTX 8000): at most 5.4e-11 row-wise over 478 small inputs and 1.2e-13 over the four valve and device runs, with either matching. Rows still between 1e-9 and 1e-6 after the refinement are counted as near misses and accepted (refining near misses too was decided December 19, 2026: with the scaling, beam solves landed at 4.6e-7 to 9.8e-7 and were left there, where one step gives 1e-16; healthy solves are at 7e-11 or below, so it stays rare); the normwise error is recorded; a factorization in which cuDSS perturbed pivots (`npivots`) is counted and warned of (`CudssPivotWarning`) and does not raise: those measured with one perturbed pivot gave correct solutions. A Krylov solution of "cudss-reuse" is held to its normwise backward error against the current matrix instead (`KRYLOV_NORMWISE_TOL`, 1e-7, above the 1e-10 sqrt(N) that GMRES's own test allows; healthy runs gave 1e-10 at most, and single rows up to 0.997, so the row-wise test does not apply to it). A failed test inside a reused solve, of a substitution in GMRES or of the Krylov solution, is handled as factors that do not converge: the solver refactors and solves directly, and that solve is tested in full (`cudss_reuse.STATS["krylov_refused"]`). The cost, measured alone on the card (cudss-lazy, three runs each): 1.2 and 1.3 % of the wall time of Parametric_Mitral and P2Prolapse_Mitral, with every count and the end state as without the test; on the tangent of P2Prolapse_Mitral (44,646 unknowns), 0.25 ms more per one-column back-solve (1.46 to 1.71 ms), and 15, 18 and 30 % more for 8, 64 and 256 columns at once (256: 41.9 to 54.5 ms), where the kernel reads the matrix once per column. With "cudss-reuse" every GMRES iteration's substitution is tested, one read to the host each: on mc_clip_d with the nonlinear `reuse` (1,791 Krylov iterations, 244 reused solves; three runs each, alone on the card) the test took 0.43 s, 3.6 % of the wall time, and the median wall time went from 11.63 to 12.04 s (3.5 %), with every count as without it. Counters: `cudss.STATS` (`checked_columns`, `check_failures` (the raises), `near_misses` and `rowwise_max` (of the solutions accepted), `normwise_max`, `seconds_check`, `perturbed_factorizations`, `npivots_max`, `refined_solves`, `refined_columns`, `refined_rowwise_max` (before the refinement)) and `cudss_reuse.STATS["krylov_normwise_max"]`. Tests: `tests/test_cudss_guard.py`. FEBio has no counterpart: its direct solvers return what Pardiso returns.

**Every factored matrix is scaled first (December 19, 2026).** Both cuDSS modules factor S M S instead of M, with S = diag(s): `cudss.scale_held`, four sweeps (`SCALE_SWEEPS`) of a symmetric equilibration in the max norm (Ruiz, RAL-TR-2001-034, 2001, with one scaling for rows and columns), each scaling row and column i of the current values by 1 / sqrt of the row's largest entry (1 for a row that is zero or not finite, so a singular or NaN matrix stays so for the backward error test); s is the product of the sweeps. Two Warp kernels per sweep work on the CSR values in place, one for the row maxima and one over the stored entries. One sweep makes a row's largest entry 1 only where it sits on the diagonal: an unknown scaled by d and coupled to others keeps a scaled diagonal near d, and with the matching off one sweep failed for a coupled unknown of the thin shell scaled by 1e-14 or less or 1e12 or more. Four sweeps solved every such case from 1e-30 to 1e20, and every unknown scaled at random between 1e-10 and 1e10, with the smallest scaled diagonal 2.9e-4. FEBio's own solvers leave scaling to Pardiso. A back-solve of b solves (S M S) y = s b and returns x = s y; the backward error test is of the scaled system the solver holds, and its row-wise errors are those of M with x (Oettli and Prager's measure is invariant under positive diagonal scaling of rows and unknowns). Where it runs: `CudssSolver.factor` and `PaddedCudssSolver._factor`, and before each analysis, so the analysis sees the values it will factor; `back_solve`, `cudss.solve_columns` (`back_solve_many`, the forward sensitivities and the adjoint) and `_substitute` (every direct solve of the padded, lazy and reused solvers). The scaling `s` belongs to the matrix factored: in "cudss-reuse" the factors of one matrix, with its scaling, precondition the Krylov solve of the next, which, with its normwise test, stays on the unscaled current matrix. Why: with cuDSS's matching off, pivots below an absolute threshold are perturbed, near 1e-13 as measured with cuDSS 1.0.0's default `pivot_eps` (-1 as nvmath-python's factorization configuration reads it back; with `pivot_eps` set to 0 a pivot of 1e-24 is not perturbed), so a regular matrix whose rows are small is solved wrong. Measured on the tangent of a thin shell, 630 unknowns, with the matching off: times 1e-10, one pivot perturbed and a row-wise error of 1.7e-5; times 1e-14, 573 of 630 perturbed and 0.82; one unknown scaled by 1e-12, a row-wise error of 1.0. Scaled, the same matrices solve to round-off at every scale from 1e-24 to 1e12, matching on or off. With the matching on (cuDSS 1.0's default, which scales as well) the scaling changes the result by round-off: on Parametric_Mitral, P2Prolapse_Mitral, Dilation_Mitral and tv_small_deploy every count is as without it and the end displacement within 2.4e-16; mc_clip_d gives 83 or 84 steps run to run with or without it. Cost, alone on the card (Quadro RTX 8000, FEBIO_WARP preset, first-state tangent, median of 50): with four sweeps 0.74 ms a factorization on P2Prolapse_Mitral and 0.78 ms on Dilation_Mitral (2.4 million entries), 0.49 ms on Parametric_Mitral, 0.15 ms on the small inputs; one sweep took 0.20, 0.21 and 0.14 ms, about the copy of the values into the CSR buffer. One thread per row for the second kernel took 1.1 ms a sweep on the valves, from its scattered writes. What the scaling gives up: a row whose entries are round-off is scaled to 1 like any other, and solved. In `tests/test_truss_gradient_table.py` (a node held only by slack tension-only trusses) such rows have maxima from 6e-17 down to 4e-206 of the others; without the scaling cuDSS perturbed the pivot of the 6e-17 row and the backward error test refused the solve (row-wise 1.0), with it the solve passes with |x| near 1e12 and the run is refused later by the check for nodes held only by slack trusses. Decided (December 19, 2026): accepted, with no floor. The backward error measure is scale invariant, and no threshold separates a row of round-off from one legitimately small by its units (the tests hold a matrix times 1e-24 as regular); a floor would bring back the dependence on units that the scaling removes; the refusal without the scaling came from cuDSS's absolute pivot threshold, not from a test of singularity; and such a mechanism is loud, |x| near 1e12, and caught later by the check for nodes held only by slack trusses (`tests/test_truss_gradient_table.py`). Counters: `cudss.STATS["scalings"]`, `["seconds_scale"]`. Tests: `tests/test_cudss_scaling.py`, each with the matching off (this package's setting, below), where the scale and unknown cases fail without the scaling, and the tangent at three scales also with cuDSS's own matching (AUTO).

**Every cuDSS setting is pinned (December 19, 2026).** Each solver of both cuDSS modules sets every cuDSS setting before its analysis (`cudss.pin_settings`, the table `cudss.SETTINGS`), so that a solve does not depend on the defaults of the cuDSS or nvmath-python release installed. The values are cuDSS 1.0.0's defaults, as read back from a factored solver through nvmath-python 1.1.0, except the matching, which is off (`cudss.MATCHING`, "NONE"; "AUTO" gives cuDSS 1.0's own). Why the matching is off: the scaling above does for small pivots what the matching's scaling did, and the matching's permutation is computed from the values the analysis sees, so a solve depended on the matrix the analysis happened to see; with it off the analyses of the valve runs took half the time, and the runs 19 to 23 % less, with every count as with it ([cudss_settings.md](cudss_settings.md), cuDSS 1.0.0, Quadro RTX 8000). What the matching would protect is a structurally zero diagonal, which constraints held by true Lagrange multipliers give; this package builds none (`laugon` LAGMULT is refused, constraints/rigid_parts.py and contact/tied.py). With the matching on, a reused analysis keeps the matching computed from the values it was given, as the cuDSS team confirms; with a user permutation cuDSS turns the matching off. `tests/test_cudss_settings.py` reads the whole configuration of a fresh solver of each method back through cudssConfigGet (`_cudss_backend.read_config`) against a recorded table, integers exactly and floats to 1e-12, so a release that changes a default or adds a parameter fails there until this table is updated.

**Rules for every cuDSS solver (December 19, 2026).** The cuDSS solvers of this package, and of any package built on it, follow one sequence, which the open classes own (`cudss.FactorOptions`, the base of `CudssSolver` and `PaddedCudssSolver`):

1. A cuDSS solver is made only by `cudss.make_solver`, which builds the type (GENERAL, or SYMMETRIC with the LOWER view) and pins every setting (`pin_settings`; the pivot epsilon by the precision of the matrix). Nothing else calls nvmath-python's constructor; `tests/test_cudss_settings.py` checks the source of this package for it.
2. The matrix is scaled (`scale_held`) before each analysis and factorization, in FP64, and copied to the precision of the factors; perturbed pivots are counted (`count_pivots`); every direct back-solve is refined as the solver's `refine` says and passes the backward error test (`check`, through `solve_held` or `solve_columns`), with the thresholds of its precision (`guard_thresholds`).
3. A solver that fails is discarded from the registry that keeps it (`solver.registry`, `discard`); registries key on `cudss.settings_key()`, to which a new setting is added once.
4. Each solver class has a read-back test (`cudss.assert_pinned`, which compares the configuration cuDSS reads back with `cudss.expected_config`, built from `SETTINGS`, `READ_BACK`, the precision and the overrides) and the behaviour checks of `tests/test_cudss_guard.py`, `test_cudss_scaling.py` and `test_cudss_failure.py` (a zero row, units, an analysis on a singular matrix). The table proves the settings; the behaviour checks prove that the scaling and the test ran.
5. At every move of the Warp, cuDSS, nvmath-python or CuPy pin, and at every change to this sequence: the read-back test, and the applications timed alone with analysis seconds and counts against the previous pin ([testing.md](testing.md), section 8).
6. A stand-alone probe of cuDSS itself may build a solver directly. It states its settings, and its numbers are not quoted as a solver's timing.

[cudss_settings.md](cudss_settings.md) keeps the reasons for the settings.

**FP32 factors (December 19, 2026).** A choice of a run, for exploration: `run(factor_dtype="float32", refine=1)`, the keys `factor_dtype` and `refine` of a run file, or `--factor-dtype` and `--refine` (`tools/measure_newton.py` takes the same), with any cuDSS method. The matrix is scaled in FP64, so that its entries reach FP32 near 1 whatever the units and the absolute pivot epsilon means the same on every model; a float32 copy is factored, with the pivot epsilon pinned at 1e-5 (cuDSS's own value for single precision); each right-hand side is cast to float32 for the substitution, and the solution back to FP64; `refine` steps (0 or 1) of refinement form the residual in FP64 against the FP64 scaled matrix; the backward error test is in FP64 against the same. FP64's thresholds are wrong for FP32: a solution is refused above 1e-4 after one refinement (`FP32_ROWWISE_TOL`) and above 1e-3 without (`FP32_ROWWISE_TOL_UNREFINED`), with no near miss and no refinement by the test. The thresholds come from a record of every solve of the four applications (`febio_warp` preset, "cudss", 4,560 solves, the test recording only; cuDSS 1.0.0, Quadro RTX 8000): cuDSS 1.0's own `CUDSS_CONFIG_DOWNCAST_FACTORS` factors in FP64 and stores the factors in FP32: it saves the memory of the stored factors, not the peak or the factorization time, where the copy here gains both. Not tried (pinned off).

| Application | Solves | Without refinement: largest row-wise error (99.9 %) | After one step | Counts against FP64 |
| --- | --- | --- | --- | --- |
| Parametric_Mitral | 840 | 5.2e-7 (3.6e-7) | 2.3e-12 | the same, both |
| P2Prolapse_Mitral | 1,618 | 5.2e-7 (3.5e-7) | 1.1e-11 | the same, both |
| Dilation_Mitral | 1,642 | 2.8e-6 (2.0e-6) | 5.6e-11 | the same, both |
| tv_small_deploy | 460 | 4.1e-5 (3.5e-5; 9 solves above 1e-5) | 2.1e-8 | one more analysis (122) without refinement; the same with it |

With one refinement every end displacement is that of FP64 to 1e-12 relative. With FP32 factors one refinement is the default (`cudss.default_refine`); none is had by asking for `refine=0`. The backward error test does not bound the forward error. On the thin shell of `tests/test_cudss_precision.py` (Contraction), a tangent of condition about 1e8, the FP32 solve with one refinement passed its test and was 20 % from the FP64 one (0.45 without refinement, 0.08 with two). What shows it is the refinement itself: its contraction rho = \|r1\|_inf / \|r0\|_inf, the residual after the step over the one before, is about cond(M) times the unit round-off of the factors (Higham, section 12.1), 0.28 to 0.64 on the shell, at most 2e-7 on a solid's tangent, and at most 2.6e-3 on every solve of the four applications (FP32 with one refinement, `febio_warp` preset, "cudss": Parametric_Mitral 2.2e-5, P2Prolapse_Mitral 2.8e-5, Dilation_Mitral 2.0e-5, tv_small_deploy 2.6e-3; no solve above 0.1). It is measured with FP32 factors only, and only for a column whose residual before the step is above 4.4e-13 of its largest right-hand side entry (`cudss.CONTRACTION_FLOOR`): FP64 factors refined once start at round-off, where the ratio of two round-off residuals is near 1 and says nothing. Above 0.1 (`cudss.CONTRACTION_TOL`) a Newton solve is used, with a warning once per run (`CudssRefinementWarning`) and a count (`cudss.STATS["slow_refinements"]`, the largest in `["contraction_max"]`; the run's own in its log, "FP32 refinement: largest contraction ...; n solves above 0.1"), because Newton's FP64 residual keeps the run on its equations; several right-hand sides (`back_solve_many`: a sensitivity or an adjoint, with no Newton after it) are refused. A result to report is made with FP64. A run with FP32 factors says so in its log ("FP32 factors, no refinement", "FP32 factors, 1 refinement in FP64"), and every run, the default too, in its line on the linear solve ("Linear presets", section 2); the `febio_warp` preset is unchanged. Time, each application alone on one of two Quadro RTX 8000 ("cudss", `febio_warp` preset, three runs after a warm one, interleaved; the fastest run and, in brackets, the median, in seconds):

| Application | Before this change | FP64 | FP32, 1 refinement | FP32, none |
| --- | --- | --- | --- | --- |
| Parametric_Mitral | 17.1 (17.2) | 17.1 (17.2) | 16.3 (16.4) | 15.4 (15.4) |
| P2Prolapse_Mitral | 42.7 (47.4) | 42.2 (42.7) | 37.3 (40.3) | 35.1 (35.1) |
| Dilation_Mitral | 56.2 (58.2) | 56.3 (57.4) | 54.7 (71.0) | 49.5 (61.9) |
| tv_small_deploy | 13.0 (13.5) | 13.0 (14.4) | 12.4 (12.5) | 12.2 (15.3) |

FP64 is as fast as before, with the same counts and end displacements to 2e-14 relative. FP32 gains 3 to 12 % of the whole run with one refinement (fastest runs), because the factorization (0.4 to 0.5 of FP64's) is only part of a step; its counts are those of FP64, and its end displacements agree with FP64's to 2e-13 relative (to 6e-8 without refinement, where tv_small_deploy's analyses varied from 121 to 123). The card was alone, the processor not: the second and third runs of P2Prolapse_Mitral, Dilation_Mitral and tv_small_deploy shared it with runs on the other card, which is what spreads their medians, up to 30 % above the fastest. Tests: `tests/test_cudss_precision.py`; the read-back of `tests/test_cudss_settings.py` has FP32 rows.

Rerun with the processor quiet (open 5412e91, December 19, 2026; card alone, nothing else on the host; one warm round, then three rounds with the arms interleaved; seconds, fastest run, median in brackets):

| Application | FP64 | FP32, 1 refinement | FP32, none |
| --- | --- | --- | --- |
| Parametric_Mitral | 17.2 (18.0) | 16.7 (16.7) | 15.4 (15.4) |
| P2Prolapse_Mitral | 42.1 (42.2) | 37.9 (38.0) | 35.4 (35.5) |
| Dilation_Mitral | 57.6 (58.7) | 51.2 (51.5) | 49.1 (52.5) |
| tv_small_deploy | 13.0 (15.8) | 12.5 (15.9) | 12.3 (12.9) |

It confirms the first table: FP32 with one refinement is 3 to 11 % faster than FP64 (fastest runs), and 5 to 16 % without refinement. The counts are FP64's in every run, except the analyses of tv_small_deploy without refinement (119 to 124, against 121); end displacements agree with FP64's to 2e-13 relative with one refinement and to 7e-8 without. Four of the 36 timed runs were 1.5 to 2.7 times slower than the others of their arm, with no other job on the host, which is why the fastest run is the figure and the median is given beside it.

**Automatic refinement (December 19, 2026).** `refine="auto"`, with FP32 factors only and only by name (`run(factor_dtype="float32", refine="auto")`, `refine = "auto"` of a run file, `--refine auto`, the linear preset `fp32-copy-fp64-auto`; FP32 without a refinement given is still one step). The fixed refinements keep the contraction above, unchanged. "auto" measures the refinement by its corrections, not its residuals: after step k the correction dx_k is measured against the solution, delta_k = \|dx_k\|_inf / \|x_k\|_inf (the worst column), the step ratio is delta_k / delta_(k-1) with delta_0 = 1, and the forward error after the step is estimated as est_k = delta_k q / (1 - q), q the largest step ratio seen (`cudss._refine_auto`). Refinement converges as (cond(M) u)^k, so the first correction is already the forward error of the unrefined solution, which the residual and the row-wise backward error cannot bound (on the shell the row-wise error was 1e-7 after every step while the forward error was 0.44, then 0.20).

- **Stop** at est_k <= 1e-6 (`AUTO_TOL`), after two steps at least (`AUTO_MIN_STEPS`). After one step the step ratio is delta_1 itself, not a ratio of two corrections, and a slowly converging part of the error that is small in the first correction goes unseen: a stand-in with one such mode (step ratio 0.45, a part 1e-4 of the right-hand side) was accepted after one step at a forward error of 2.5e-5, and the second step stalls it. The second step costs about 1.5 ms on the valves. A correction below 1e-12 of the solution is round-off and ends the refinement at any step (`STEP_FLOOR`).
- **Stall** at a step ratio above 0.1 (`STEP_RATIO_STALL`), at a correction or solution that is not finite, or still above 1e-6 after 6 steps (`AUTO_MAX_STEPS`; at 0.1, six steps reach 1e-6). The solver then analyses and factors the same scaled matrix in FP64 and solves again (`FactorOptions._fall_back`, through `make_solver`, so its settings are pinned and read back as any solver's), and every cuDSS solve of the run after it is FP64: a stall comes from the matrix, not the right-hand side, and going back would cost another analysis. The lazy and grow-only solvers keep FP64 at their later analyses.
- **Log and counters.** The run's line on its factors reads "FP32 factors, refinement in FP64 to 1e-06, FP64 factors on a stall"; its end line "FP32 refinement to 1e-06: solves by steps 1: n1, 2: n2, ...; largest step ratio q; m fallbacks to FP64 factors (s s)"; a fallback warns once per run (`CudssFallbackWarning`). `cudss.STATS` counts `auto_solves`, `auto_steps`, `auto_steps_max`, `step_ratio_max`, `fallbacks` and `seconds_fallback`.
- **A kept solver that fell back** is FP64 under a key that says FP32; the next run drops it at its start (`warp_linear.cudss_factors`), so every run starts on FP32 factors; a registered solver drops its own in `drop_fallen_back()` ("A solver of one's own").
- **The choice and the record are the run's (December 20, 2026).** `warp_linear.cudss_factors` holds a run's `factor_dtype`, `refine`, counters and fallback in a `cudss.RunOptions` in a context variable for the run, not in the module: `settings_key`, `resolve_factor_options`, the solver classes and the counters read the run's (`cudss.factor_options`, `run_refinement`), and outside every run the module's `FACTOR_DTYPE` and `REFINE` (an adjoint solved after a run, a solver made directly). At the end of the run its record is copied into `cudss.RUN_REFINEMENT`, where the caller reads it. So a run's choice does not reach code in another thread or after the run. It does not make cuDSS itself usable from threads: cuDSS is not thread-safe, and nvmath-python 1.1's cuDSS interface fails in a thread other than the one that imported it; two runs at once of one size and settings would also share a kept solver. `tests/test_cudss_run_options.py`.

Measured (cuDSS 1.0.0, Quadro RTX 8000; one card of the two, shared, so the times are indicative):

| Matrix or run | Step ratio | Steps of "auto" | Outcome |
| --- | --- | --- | --- |
| Thin shell, sh_cf_cantilever_quad4_t01_h05 (cond(S M S) 4.8e7) | 0.45 at every step; no pivot perturbed at any pivot epsilon from 1e-5 to 1e-9 | stall at step 1 or 2 | FP64 factors; the solution FP64's |
| The same shell at thickness 0.3 / 0.03 / 0.01 | 0.01 / 0.66 / 1.0 (no convergence) | — | the thinner shells cannot be solved on FP32 factors |
| First tangents of Parametric_Mitral / P2Prolapse_Mitral / Dilation_Mitral | 2e-2 / 3e-3 / 2e-3 | 3 / 1 to 2 / 1 to 2 | FP32 |
| Newton solves of the four applications (`febio_warp` preset, "cudss", 4,560 solves) | 3e-5 at most on the valves, 1.9e-3 on tv_small_deploy | 1 under the rule without `AUTO_MIN_STEPS` (tv_small_deploy: 4 solves of 460 took 2); now 2 | every count and the end displacement as with FP64 factors; no fallback |

Every Newton solve of those runs was also solved with FP64 factors of the same matrix: the forward error of "auto" was at most 1.2e-6 (tv_small_deploy) and 7e-10 on the valves, and no solve had est <= 1e-6 with an error above 1e-5. Where the error was above 1e-7 the estimate was 0.23 to 2.2 times it. After one step the step ratio is delta_1, below the next step's where that is larger, and the estimate read up to 50 times low, on errors of 3e-8 or less. A fallback forced at every analysis gave FP64's counts, at 107 ms (P2Prolapse_Mitral) and 162 ms (Dilation_Mitral) a fallback, analysis included; a step of refinement costs about 1.5 ms, so "auto", two steps a solve, costs about 1.5 ms a solve more than `refine=1`. These runs were made with the rule of one step at least, before `AUTO_MIN_STEPS`; the second step's step ratio, measured on the matrices, was 1e-3 or less on the converged tangents, 4.4e-3 or less on the first tangents of P2Prolapse_Mitral and Dilation_Mitral, and 2.1e-2 on Parametric_Mitral's: far below 0.1. The GPU gate is what confirms the runs under the two-step rule. Not offered: a fixed count above 1, a condition estimate (cond1 does not tell the shell from tv_small_deploy, whose cond1 of 7e8 is 5e3 after the scaling), and FP64 GMRES preconditioned by the FP32 factors (GMRES-IR; 9 substitutions on the shell, 2 to 5 on the valves), which would pay only where FP64 factors do not fit or cost more than about 100 substitutions.

**What "auto" is for (December 20, 2026).** "auto" is a setting for safety, not for speed: where FP32 factors serve, it gives their solution checked to 1e-6, and where they do not, FP64's. It is not faster than FP64 on the applications: on Parametric_Mitral it took about 4 % more than `fp64-lazy` (the `febio_warp` preset, alone on one card). On a model whose first step is driven by contact and has badly conditioned tangents (contraction of the refinement near 1 on FP32 factors, about a hundred perturbed pivots in that step), "auto" fell back to FP64 factors in its first solves and so ran at FP64's speed. Started only after that step, on a run restarted from its end state (`run(start=...)`), it still fell back early in the next step, at a step ratio just above 0.1. What was measured to pay there is a fixed choice per stretch of the run: FP64 factors for the contact-driven first step, then FP32 factors with one refinement from its end state, which held the model's counts and end state (0.6 of FP64's time, an exploration run). A smaller pivot epsilon for FP32 factors (1e-7 in place of 1e-5) removed the perturbed pivots of that first step but not the slow refinement, nor the drift of its end state from FP64's. A setting per analysis step, a retry of FP32 after a fallback and a stall rule by cost were weighed and not built: the fixed recipe above already gives the gain, through `run(start=...)`, with nothing added.

**The transpose solve in the adjoint (December 20, 2026).** The adjoint solve K^T lambda = dJ/du with a cuDSS method factors K and solves with its transpose on those factors: cuDSS's solve mode `CUDSS_SOLVE_MODE_TRANSPOSE`, set through the bindings' configuration for that solve and set back to `NORMAL` after it (`cudss.transposed`), so that the pinned settings read back unchanged. Before, it factored `warp.sparse.bsr_transposed(K)`. The solver holds S K S (the scaling above), whose transpose is S K^T S, so the same scaling serves; the refinement and the backward error test run against the transpose of the held matrix, whose pattern and map are made once per pattern. It serves "cudss", "cudss-padded", "cudss-lazy" and "cudss-reuse" (which factors here, with no reuse of older factors), on FP64 and FP32 factors and on several right-hand sides; with the COLAMD reorderings, where cuDSS has no transpose solve, it is refused and the transposed matrix is factored, as for every other method (`warp_linear.transpose_solvable`). `adjoint.TRANSPOSE_SOLVE = False` gives the transposed matrix back. Gradient: the same, the adjoint of the exact tangent; on the open mitral closure the 161 gradients of the reverse sweep agree with the transposed matrix's to 3e-13. Speed: none on that sweep, 24 to 26 s either way with 159 analyses either way (`febio_warp` preset, FP64, "cudss"), because the tangent's pattern is symmetric, so K^T never needed an analysis of its own, and every state of the sweep has a tangent of its own to factor; the analyses come from the contact pattern, which changes from one stored state to the next. It does not reuse Newton's factors: those are of the tangent at the last iterate, not at the converged state. On factors of a float32 copy the transpose solve is as accurate as the normal one (on a sliding-elastic tangent, 2.5e-6 to 7.7e-6 of the largest entry without refinement and 1.7e-10 to 2.4e-9 with one step, the normal solve 2.0e-6 to 1.1e-5 and 2.1e-10 to 3.0e-9). cuDSS 1.0.0.35, nvmath-python 1.1.0, Quadro RTX 8000; [record](../../findings/2026-12-20_cudss-transpose-adjoint.md). Tests: `tests/test_cudss_transpose.py`.

**The symmetric type (December 19, 2026).** `CudssSolver`, `PaddedCudssSolver` and `LazyCudssSolver` take `symmetric=True`: cuDSS's SYMMETRIC type with the LOWER view (LDL^T, Bunch-Kaufman pivoting within the diagonal block under the pinned PIVOT_AUTO), on the full matrix given. The pinned settings read back the same as for GENERAL. Since only the lower triangle is factored, a matrix that is not symmetric would be solved wrong without a sign, so its symmetry ||M - M^T||_F / ||M||_F is checked at each analysis, every 20th factorization (`SYMMETRY_EVERY`) and before several right-hand sides, and above 1e-10 (`SYMMETRY_TOL`) refused; the backward error test, against the full matrix, catches a larger asymmetry at every solve. No method of a run uses it (decision L4): it is for a package built on this one. FEBio's counterpart is Pardiso's symmetric indefinite type under `symmetric_stiffness`, which mirrors the lower triangle of a matrix that is not symmetric where this refuses it. The cuDSS team expects about half the memory and a factorization 1.5 to 2 times faster than with the same matrix as GENERAL; on their indefinite stand-in matrix the factors had 45 percent fewer nonzeros and the factorization was 1.2 times faster. Not measured here on the valve matrices, and the inertia that the factorization reports (`.inertia`) is not read.

| cuDSS parameter | Set | cuDSS 1.0.0 default | What it is |
| --- | --- | --- | --- |
| `MATCHING_ALG` | `NONE` (`cudss.MATCHING`) | `AUTO` | Matching (a permutation, with a scaling, for a heavy diagonal) |
| `REORDERING_ALG` | `DEFAULT` (`cudss_reuse.REORDERING` may change it) | `DEFAULT` | Fill-reducing reordering |
| `PIVOT_TYPE`, `PIVOT_THRESHOLD` | `PIVOT_AUTO`, 1.0 | the same | Pivoting within the supernodes |
| `PIVOT_EPSILON`, `PIVOT_EPSILON_ALG` | 1e-13, `DEFAULT` | -1 (resolved to 1e-13 at the factorization), `DEFAULT` | A pivot below this is perturbed (counted, `npivots`); with the matching and the scaling off, 1e-13 and -1 perturbed the same pivots at every scale tried |
| `IR_N_STEPS` | 0 | 0 | cuDSS's own refinement: none; `cudss.check` refines once |
| `USE_SUPERPANELS` | 1 | 1 | Superpanels in the factorization |
| `HYBRID_MEMORY_MODE`, `HYBRID_EXECUTE_MODE` | 0, 0 | 0, 0 | Factors and execution on the device only |
| `DOWNCAST_FACTORS`, `EMULATION_MANTISSA_BIT_COUNT` | `DISABLED`, 0 | the same | Factors in double precision, no emulation |
| `MEMORY_OPTIMIZATION_SETTING` | `DEFAULT` | `DEFAULT` | Memory use |
| `FORCE_NONSYMMETRIC_MATCHING` | 0 | 0 | Matching of a symmetric matrix as a general one (no matching here) |
| `FACTORIZATION_ALG`, `SOLVE_ALG` | `DEFAULT` | `DEFAULT` | Algorithms of the factorization and the solve |
| `DETERMINISTIC_MODE` | 1 with `cudss.DETERMINISTIC`, else 0 | 0 | Repeatable results (section 6, "Repeatability") |
| `HOST_NTHREADS` | not set (-1) unless `cudss_reuse.HOST_THREADS` | -1 | Host threads of the analysis |

The other parameters (`ND_NLEVELS` 10, `ND_UBFACTOR` 20, `MAX_LU_NNZ` -1, `IR_TOL` 0, the Schur, batch, solve-mode and device parameters) are not set; the read-back test holds them at these values.

**Several right-hand sides in one call** (built November 30, for the forward sensitivities of [sensitivity.md](sensitivity.md), section 11). The object `factor` returns also has `back_solve_many(B)`: `B` and the result are two-dimensional `vec3d` arrays on the device, one right-hand side per row. FEBio's `LinearSolver::BackSolve` takes one vector; Pardiso itself takes several.

| Method | `back_solve_many` |
| --- | --- |
| `"direct"`, `"sparse"` | SuperLU's solve with a matrix right-hand side, one call |
| `"cudss"`, `"cudss-padded"`, `"cudss-reuse"` | cuDSS's solve phase with a right-hand side of k columns, all rows of `B` in one call, on the factors of the solver that also serves `back_solve`. With `factor(..., columns=c)`, at most c rows per call (a bound on memory). With cuDSS's deterministic mode on (`cudss.DETERMINISTIC`), row by row, since the mode supports one right-hand side ([cuDSS documentation](https://docs.nvidia.com/cuda/cudss/)) |
| `"cg"`, `"bicgstab"`, `"gmres"` | Row by row: one Krylov solve each |

How the cuDSS methods take k columns on factors made for a vector: nvmath-python 1.0.1 fixes the shape of the right-hand side when a `DirectSolver` is made, and `reset_operands` refuses another shape, by our reading and as tried on November 30 ("The shape of 'b' ((3000, 7)) doesn't match the original one ((3000,))"). Until December 3 a matrix right-hand side therefore had a solver of its own per number of columns, with its own analysis and factors. cuDSS's solve phase itself takes a dense right-hand side of any number of columns on the factors at hand (`cudssExecute` with `CUDSS_PHASE_SOLVE`), as the cuDSS team pointed out, so `solvers/linear/_cudss_backend.py` calls it directly through nvmath-python's bindings. That uses attributes nvmath-python 1.0.1 keeps for itself (`handle`, `config_ptr`, `data_ptr`, `a_ptr`); the backend module is the only place that reads them. Now one solver per device and size of system serves a vector and any number of columns, so the forward sensitivities share the analysis and factors of the solver Newton uses. Measured November 30 with nvmath-python 1.0.1 and cuDSS 0.8.0.10 on a Quadro RTX 8000, on a shell-like matrix of 30,000 unknowns: a factorization 10 ms; a solve of 1, 16, 144 and 1,024 right-hand sides 0.9, 2.3, 10.6 and 68 ms. Measured again December 3 (Warp 1.20.0, the same GPU and versions, a 100 by 100 grid of nodes each coupled to its eight neighbours, 30,000 unknowns, single runs after a first call): 1.1, 2.4, 12 and 79 ms with a solver per number of columns, and the same with the one solver, so the direct call costs nothing over `DirectSolver.solve`. On `examples/valve/closure_jacobian.py` the one solver lowered the peak device memory of the run from 6.6 to 5.8 GB; the analyses of a forward sweep stayed at about 192, since the contact pattern changes from one stored state to the next whichever solver holds it. Tests: `tests/test_linear_solvers.py` (host and Krylov), `tests/test_cudss_reuse.py` (cuDSS: 1, 8 and 256 columns on the factors of a vector solver against column-by-column solves, on both cuDSS solvers).

### FEBio's quasi-Newton strategy

Built November 28 in `solvers/nonlinear/newton.py`: a `Strategy` object beside `solve_step`, which keeps the line search, the convergence check and the contact step rule. A run chooses it through `build_system(model, nonlinear=...)`, and `run` makes one strategy object per analysis step, as FEBio has one solver per step ([deviations.md](deviations.md), table of defaults):

| `nonlinear` | Strategy | What it does |
| --- | --- | --- |
| `"newton"` | `FullNewton` | The tangent reformed and factored in every iteration, whatever the input asks. The default until December 1, 2026 |
| `"input"` | `BFGS`, `Broyden`, `ModifiedNewton` | What the input asks in `qn_method`, as FEBio runs it (`FESolidSolver2::Quasin`, `FENewtonSolver::QNInit`, `QNUpdate` and `ReformStiffness`, `BFGSSolver`, `FEBroydenStrategy`). JFNK is not built and is refused |
| `"reuse"` | `FullNewton` with `"cudss-reuse"` | The exact tangent every iteration, solved with older factors as a preconditioner (above) |

The tangent the strategy gets is a second choice, independent of the first, `build_system(model, material_tangent=...)`: `"febio"` (the default since December 1, 2026), which adds the term of a material's `tangent_scale` ([materials.md](materials.md), T14 as built), or `"exact"`, the derivative of the stress whatever the input states. Any strategy runs with either. Without such a material the two are one. FEBio's whole iteration path is `nonlinear="input"` with `material_tangent="febio"`, the two defaults, with FEBio's value in every other area, which `**FEBIO` gives. The settings of the input's solver block (`max_ups`, `reform_each_time_step`, `cmax`, `qn_method`) are read as FEBio reads them; a run with other values changes them in the input or on the model record, as `tools/measure_newton.py --solver NAME=VALUE` does.

What FEBio's loop does, as read from its source at `e4df3f8` and built here:

- **Start of a step.** The stiffness is reformed if `reform_each_time_step` is set, if `max_ups` is 0, or if a reformation is forced (the first time step of an analysis step; the time step before failed). The update count is not zeroed at a step start (`FESolidSolver2::Quasin` leaves `m_nups` alone; only a reformation zeroes it), so a step that keeps the old factors also keeps the update pairs and their count, and the reformation at `max_ups` can fall inside it.
- **Solve.** The stored pairs are applied to the right-hand side newest first, then one back substitution with the factors at hand, then the pairs oldest first. No tangent is built.
- **After an iteration that did not converge.** A line search step below `lsmin` forces a reformation. So does an energy norm above its largest value so far, with `diverge_reform`, and the reference norms of the convergence test then restart from that iterate. Both also hold back convergence in that iteration. Otherwise an update is tried; it is refused, and the stiffness reformed, when `max_ups` is 0, when the update count has reached `max_ups` - 1 (so at most 9 updates with the default 10), or when `c = sqrt(|D.G / D.H|)` exceeds `cmax`.
- **An update** stores `v = -c H - G` and `w = D / (D.G)`, with `D` the step taken, `G = R0 - R1` and `H = s R0`. FEBio's test that the update is positive definite is commented out in its source and `c` uses the absolute value; the same here.
- **A reformation** builds and factors the tangent at the current state, zeroes the update count and counts toward `max_refs`; one more than `max_refs` fails the step.
- The pairs are two device arrays of shape (`max_buffer_size`, n). A solve is a fixed sequence of launches with nothing read back: each inner product is written into a one-entry slice of a device array (`wp.utils.array_inner(..., out=)`, which on CUDA is a reduction and not an atomic sum) and the vector update after it reads the number there. The iterative solvers of `warp.optim.linear` keep their scalars in device arrays in the same way, as read in Warp 1.19.0. Only the two inner products that decide on `cmax` come to the host, in one read.

**Broyden** (`FEBroydenStrategy`, for a stiffness that is not symmetric). FEBio updates the inverse so that it maps the change of the residual of the last step to that step, `H_new = H + (d - H G) d^T H / (d^T H G)`, and stores per update two vectors and a number (`R = q - du`, `D = -s du`, `rho = 1 / (D.R)`, with `q = H R1`). The solve for the next right-hand side starts from the `q` the update left and applies the newest update only, so an update costs one back substitution and the solve after it none. An update is refused at `max_ups` 0 and at `max_ups` - 1; FEBio's class reads `cmax` and does not use it. Built the same way here, with the same buffer rules.

Two things carried over from FEBio that are easy to miss. The right-hand side of a step's first iteration includes K times the prescribed increment as of the last reformation (FEBio's `m_Fd`), also in a step that does not start with one. And the strategy of `nonlinear="newton"`, `FullNewton`, is not FEBio's loop in the two rules on `lsmin` and on a growing energy norm, which it does not have; an input with `max_ups` 0 run with `nonlinear="input"`, the default, has them.

**Against FEBio's counts** (FEBio 4.13.0 at `e4df3f8`; `tests/test_febio_suite.py`, `tests/test_quasi_newton.py`). CPU and one Quadro RTX 8000.

| Problems | With `nonlinear="input"` |
| --- | --- |
| Suite, FEBio ran BFGS: `mi02`, `mi25`, `sh02` to `sh06`, `sh11`, `sh10`, `di01`, `di02`, `bt01`, `dy02`, `dy07`, `dy16`, `dy17` (16 problems), with FEBio's value in every area | FEBio's stored steps and iterations on CPU (observed equal on one machine; the test requires it there and says what would justify an allowance); the solution norm to 1e-10 (1.8e-8 on `sh06`), where full Newton agrees to 1e-5. On CUDA within 2 iterations (`sh05`: 126 against 125) |
| Suite `di03`, `mi31` | Sensitive to round-off, in FEBio as here: nine updates in a row on a poorly conditioned first step amplify the last digits to the fourth within two iterations. `di03`: stored 252 iterations, FEBio with its skyline solver 218, with MKL Pardiso 213, here 215 on CPU and 213 on CUDA. `mi31`: stored 61 steps and 748 iterations, FEBio with Pardiso 61 and 730, here 62 and 745. All agree to seven digits up to the iteration where they part |
| Suite, same path with either strategy (full Newton in FEBio, or steps too short for an update): `co62`, `mi06`, `mi24`, `sh54`, `sh56`, `sh58`, `dy01`, `sh32`, `sh34` | As with `nonlinear="newton"`: counts observed equal, `sh58` within its allowance (2 iterations on CPU; 24 iterations and 2.5e-4 on the norm on CUDA, from the measured spread) |
| The rules of the loop, each on a small input with one more setting changed so that the rule acts (stored tests, `FEBIO_RULES`) | FEBio's iterations and reformations in every step: `lstol` 0, where the energy norm grows on the Lee-Sacks patch and forces a third reformation in two steps, and the same with `diverge_reform` 0; `lsmin` 0.9, where a short line search step forces a reformation and holds back convergence; `reform_each_time_step` 0 on `ch_spring_chords`, `ch_truss_chords` and `bk_mass_damping`, where the factors, the update vectors and their count pass from step to step and, with prescribed displacements, FEBio's `m_Fd` of the last reformation enters the next step. On the Lee-Sacks patch with `reform_each_time_step` 0 the first four steps agree and the residuals to five digits; from step 5 the counts differ by one, the round-off sensitivity of `di03` again |
| `sh_lee_sacks_pressure` set to modified Newton | FEBio's iterations in every step, 1,569 over 100 steps with one reformation each (stored test) |
| Small problems with `max_ups` set to 10 and FEBio's value in every area: `sh_lee_sacks_pressure`, `sh_self_contact_fold`, `ch_spring_chords`, `ch_truss_chords`, `ch_chord_slack_tension`, `bk_mass_damping` | FEBio's iterations and reformations in every step (the Lee-Sacks patch: 779 and 107 over 100 steps). On the fold FEBio stops at step 27 on negative Jacobians, and this code stops at the same step on its contact step rule. `bk_contact_potential_patch` differs by one iteration in one step, below a residual of 1e-14. Stored as tests for the two chord inputs and the Lee-Sacks patch, with FEBio's counts in the test (`tests/test_quasi_newton.py`); the stored inputs themselves ask for `max_ups` 0 |

| The same small problems set to Broyden, `max_ups` 10 | FEBio's iterations and reformations in every step on `sh_lee_sacks_pressure` (762 and 107), `ch_spring_chords`, `ch_truss_chords`, `bk_mass_damping`, `bk_contact_potential_patch` and `sh_annulus_map`. The three `se_patch` inputs, whose tangent is not symmetric, take 104 iterations against FEBio's 105 with the same 14 reformations; their Newton tangent here is not FEBio's ([deviations.md](deviations.md), row 8b). On `sh_self_contact_fold` FEBio completes its 30 steps and this code stops at step 27 on the contact step rule, see below. Stored as tests for the same three inputs, and under the rules of the row above (`lstol` 0, `lsmin` 0.9, `reform_each_time_step` 0), where Broyden also takes FEBio's counts in every step: with the factors kept, its update vectors pass to the next step and the first solve rebuilds `q` from the new right-hand side, as `FEBroydenStrategy` does |

No runnable input asks for Broyden today. Of the 34 solid inputs of the suite that do, none passes the coverage report (they need rigid bodies, sliding-elastic between deformable surfaces, plasticity and other materials); `Dilation_Mitral.feb` asks for it and is not stored or tested here; the three public FINESSE inputs, whose tangent is not symmetric, ask for BFGS. So Broyden was compared with FEBio on inputs set to it.

**The contact step rule and quasi-Newton directions.** `solve_step` rejects a step in which a node moves farther than `R_out` in one iterate ([contact_in_run.md](contact_in_run.md)). It is this code's rule, not FEBio's, and it acts on the increment before the line search. A quasi-Newton direction can be much longer than a Newton one (13.5 against an `R_out` of 0.5 on the fold with Broyden), where FEBio's line search would shorten it and its loop would reform. With `nonlinear="input"` and `contact="febio-4.13"` (then `"febio"`) the rule is therefore one place where a run can leave FEBio's path. It is left as it is; whether FEBio's path should run without it is a question for the contact note.

Gradients: the adjoint uses the transpose of the exact tangent of each converged state, so it does not see the strategy. With the forward solve by BFGS the gradient check passes as before and the gradients are those of the full Newton run to 1e-6 (`tests/test_sensitivity_over_steps.py`).

### Strategies measured on a GPU

November 28, 2026, with `tools/measure_newton.py`. One Quadro RTX 8000 (48 GB, driver 580.82.07) of a workstation with an Intel Core i9-9940X (14 cores) under RHEL 9.8; Python 3.12.16, Warp 1.19.0, NumPy 2.5.5, CuPy 14.2.0, nvmath-python 1.0.1 with cuDSS 0.8.0.10, four host threads; double precision. The linear solver is `"cudss"` except in the rows that say otherwise. Wall times are of the run alone, without building the system, and are the mean of five runs with the smallest and largest in brackets, unless a row gives another count. The machine's other GPU and some of its cores were in use by other work at the time.

The rows give the two choices, `nonlinear` and `material_tangent`. The measurements are why the two are kept apart: the input's quasi-Newton strategy with the exact tangent is the fastest on the closure.

**The closure of the open mitral input** (`P2Prolapse_Mitral.feb`; 44,646 unknowns; smooth contact form; to time 0.02). The input asks for BFGS with `max_ups` 10 and sets `tangent_scale` 10.

| `nonlinear`, `material_tangent` | Wall time, s | Steps | Iterations | Residual evaluations | Factorizations | Analyses |
| --- | --- | --- | --- | --- | --- | --- |
| `"newton"`, `"exact"` (the defaults) | 75.1 (72.7 to 77.7) | 245 | 815 | 1,160 | 915 | 166 |
| `"input"`, `"febio"`: BFGS and `tangent_scale` 10, FEBio's path | 92.6 (90.6 to 95.8) | 469 | 4,663 | 5,169 | 604 | 198 |
| `"input"`, `"exact"`: BFGS, exact tangent | 52.2 (50.9 to 53.3) | 254 | 1,567 | 1,967 | 315 | 166 |
| `"input"`, `"exact"` with `reform_each_time_step` 0 in the input (three runs, November 29) | 47.1 (46.9 to 47.3) | 263 or 264 | 1,693 or 1,704 | 2,195 or 2,225 | 192 or 194 | 153 or 154 |
| `"input"`, `"febio"` with `reform_each_time_step` 0 (one run, November 29) | 75.2 | 408 | 4,165 | 4,611 | 392 | 163 |
| `"reuse"` (`"cudss-reuse"`) | 80.1 (77.9 to 82.1) | 245 | 815 | 1,160 | 494, and 421 solves with older factors | 162 |

Full Newton factors 915 times for 815 iterations: 100 attempts were rejected by the contact step rule after their solve. Single runs of further variants: `"input"` with the exact tangent and `max_ups` 20, 52.5 s (313 factorizations); with `max_ups` 5, 59.5 s (489); `"newton"` and `"input"`, both with the exact tangent, on the padded pattern (`"cudss-padded"`), 100.7 s and 64.8 s, with 162 analyses each, so the union pattern saves no analysis on this input in the smooth form and its larger pattern costs factorization time. With FEBio's contact form it can go the other way: `Parametric_Mitral.feb` of project 153 with FEBio's value in every area (`**FEBIO`; 590 steps, 7,322 iterations, 1,119 factorizations) took 159 s with `"cudss-padded"` (157 analyses) and 195 s with `"cudss"`, single runs on December 1, 2026 while another run used one core and the same GPU in bursts, and 1,057 s with `"direct"` ([verification.md](verification.md), step 1).

Where the time goes, from one run of each with synchronized timers (seconds; such a run is a few percent slower than an untimed one):

| `nonlinear` | Assembly of the tangent | Residual evaluations | Analysis | Factorization | Back substitution | Update pairs | Everything else | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `"newton"` | 8.3 | 1.8 | 18.6 | 35.0 | 5.2 | | 8.5 | 77.3 |
| `"input"`, `"febio"` | 9.5 | 6.6 | 20.8 | 25.0 | 9.9 | 4.1 | 20.7 | 96.6 |
| `"input"`, `"exact"` | 4.0 | 3.3 | 17.5 | 13.8 | 4.1 | 1.1 | 9.7 | 53.4 |
| `"reuse"` | 9.5 | 1.8 | 19.6 | 26.6 | 9.8 in the Krylov solves, 4.2 scattering into the union | | 12.4 | 83.9 |

**The public FINESSE HLHS input** (`FINESSE_HLHS.feb`, FEBio model repository project 137; 100 steps of the input, to time 0.01; smooth contact form). It asks for BFGS with `max_ups` 10; its `tangent_scale` is 1, so the two values of `material_tangent` are the same run, and the ten runs of the two are given together. All three FINESSE inputs ask for BFGS, although their tangent is not symmetric.

| `nonlinear` | Wall time, s | Steps | Iterations | Residual evaluations | Factorizations | Analyses |
| --- | --- | --- | --- | --- | --- | --- |
| `"newton"` | 31.1 (30.9 to 31.2) | 110 | 416 | 552 | 433 | 108 |
| `"input"`: BFGS (ten runs) | 27.9 (27.1 to 28.3) | 115 | 730 | 892 | 139 | 88 |
| `"input"` with `reform_each_time_step` 0 (three runs, November 29) | 30.7 (30.4 to 30.8) | 125 | 967 | 1,211 | 101 | 73 |
| `"input"` with the input set to Broyden (three runs) | 27.2 (27.0 to 27.5) | 115 | 780 | 943 | 139 | 89 |
| `"reuse"` | 32.2 (31.7 to 32.7) | 110 | 416 | 552 | 256, and 177 solves with older factors | 104 |
| FEBio 4.13.0, MKL Pardiso, 8 threads, BFGS (one run) | 80.5 | 110 | 877 | | 135 | |
| FEBio 4.13.0, the same, input set to Broyden (one run) | 76.2 | 112 | 892 | | 133 | |

| `nonlinear` | Assembly of the tangent | Residual evaluations | Analysis | Factorization | Back substitution | Update pairs | Everything else | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `"newton"` | 2.9 | 7.3 | 7.7 | 8.6 | 1.3 | | 2.8 | 30.6 |
| `"input"` | 1.0 | 11.1 | 6.8 | 4.2 | 1.0 | 0.5 | 3.0 | 27.7 |

FEBio's runs are of a copy of the input with `<laugon>PENALTY</laugon>` on the contact potential set to 0, which FEBio 4.13.0 does not read. Its counts are not expected to be matched here on this input: the Newton tangent of the sliding-elastic interfaces is not FEBio's ([deviations.md](deviations.md), row 8b), and the run above is in the smooth contact form. With FEBio's value in every area the run takes 117 steps, 822 iterations and 143 factorizations.

**Agreement with FEBio, with the new strategies.** As before the strategies were built:

| Input | Run | Against FEBio |
| --- | --- | --- |
| Closure, smooth contact form | `"input"` | First principal stress of the leaflet elements at FEBio's 394 output times up to 0.0135: median difference 0.55 percent (0.49 with full Newton, [contact_in_run.md](contact_in_run.md)). Contact starts at 0.00300 against 0.00304 |
| Closure, FEBio's contact form | `"input"`: 589 steps and 7,882 iterations to time 0.02, 213 s | Median difference 0.47 percent; contact area at FEBio's last time 90.7, summed from reference areas, against FEBio's 89.7 from current areas ([output.md](output.md), section 6) |
| HLHS | `"newton"`, `"input"`, `"input"` with Broyden, `"input"` with FEBio's value in every area | Leaflet node positions at the end: median difference 0.004 to 0.005 mm, 95th percentile 0.011 to 0.013 mm, where the displacement is 3.6 mm in the median. Median first principal strain 0.2125 to 0.2126 against 0.2124 |

**Counts on the closure against FEBio.** FEBio 4.13.0 with MKL Pardiso on 8 threads, on a copy of the input with `<laugon>PENALTY</laugon>` on the contact potential set to 0 (it does not read the line as published), stops in an error at time 0.0134945, as the stored run of FEBio 4.9.0 does, after the same 394 steps, 6,949 iterations and 839 reformations, with 17 failed steps; it took 1,590 s that night. Runs here to the same time, one each:

| Run | Steps | Iterations of converged steps | Factorizations | Step attempts that failed | Wall time, s |
| --- | --- | --- | --- | --- | --- |
| FEBio 4.13.0 | 394 | 6,949 | 839 | 17 | 1,590 |
| `"input"`, FEBio's value in every area | 353 | 4,139 | 660 | 61 | 126 |
| `"input"`, FEBio's contact form, other defaults | 371 | 4,333 | 639 | 33 | 122 |
| `"newton"`, FEBio's contact form | 210 | 936 | 1,822 | 156 | 244 |
| `"input"`, smooth contact form | 336 | 3,323 | 470 | 35 | 75 |

The counts are of the same order as FEBio's and not the same, where on the small problems they are the same step by step. Three things separate the paths on this input: the contact step rule, which rejects an attempt FEBio would continue (above), and with it a different sequence of step sizes; the contact points and pairs, which agree with FEBio's in their results and were not compared pair by pair; and the sensitivity of a path through 6,949 iterations with contact to the last digits, as on `di03` and `mi31`. The stresses agree as the table before this one says. With FEBio's contact form, FEBio's strategy is twice as fast as full Newton here (122 s against 244 s): that form changes its pattern at almost every reformation, and full Newton reforms 1,822 times.

**What the measurements say.**

- On the closure FEBio's whole path is the slowest of the combinations. `tangent_scale` 10 slows convergence to about ten iterations a step, the automatic time stepper answers with smaller steps, and the run takes 469 steps where the others take about 250. With the exact tangent the same strategy is the fastest: 52 s against 75 s for full Newton, and 47 s when the stiffness is not reformed at the start of every step. A third of the factorizations, twice the iterations, and an iteration without a factorization costs a few milliseconds.
- On HLHS the gain is smaller, 28 s against 31 s, because half the time there is in residual evaluations (the search of the enforcement targets), which quasi-Newton iterations multiply. Fewer reformations do not pay there.
- Reusing older factors as a preconditioner of the exact tangent was not faster than factoring every time on either input at this size: the factorizations it saves are replaced by a product and a pair of substitutions per Krylov iteration and by the larger union pattern.
- The analysis of a changed pattern is now the largest single item of a closure, 18 to 21 s in every row, and the padded pattern does not reduce it in the smooth contact form. It is the next thing worth work (requests 1 and 2 of [cudss_needs.md](cudss_needs.md); the user permutation below).
- "Everything else" is the host side of the loop: about 28 ms per converged step to copy the outputs of a state to the host (`collect`), and per iteration the reads of status codes and convergence norms, and array copies. It is a fifth of the run on FEBio's path, where iterations are many and cheap. Collecting outputs only at the states that are kept, and reading the norms of an iteration in one transfer, are the two changes it points to; neither is made here.
- Keeping the inner products of the update pairs on the device took the pair loops from 1.7 s to 1.1 s on the closure with `"input"` and the exact tangent, one percent of the run (measured against the first form, which read each inner product back to the host and is no longer in the code). A CUDA graph over the same loops could save part of the remaining second.
- Counts did not vary from run to run on these two inputs, with one exception: every repetition of a row took the same steps, iterations and factorizations, and the displacement norm at the end took at most two values, 1e-16 apart. The exception is the closure with `reform_each_time_step` 0, where one run of three took 263 steps and two took 264: update vectors that pass from step to step carry the round-off of a GPU run further.
- The rows with `reform_each_time_step` 0 were measured again on November 29, after a correction: FEBio keeps the update vectors and their count from step to step when it keeps the factors (`FESolidSolver2::Quasin` does not zero `m_nups`), and the first measurement zeroed them, which is not what FEBio does and happened to be faster on the closure (41.7 s). Every other row was run again on the corrected code and gave the same counts.

**Which to use for what**, as far as two inputs can say. Every strategy stays available with either tangent, so that someone who knows the problem class can pick, and the table is for review by those who know FEBio's solvers better than this note does. The defaults have since become `nonlinear="input"` and `material_tangent="febio"` (decision L6): what the input states is followed, and where `tangent_scale` costs time the model is given 1.

| Problem | `nonlinear`, `material_tangent` | Why |
| --- | --- | --- |
| A comparison with FEBio's iteration counts or step sizes | `"input"`, `"febio"`, with FEBio's value in every other area (`**FEBIO`; against FEBio 4.13.0 and the stored references `**FEBIO_4_13`, which has that version's stiffness of mass damping and of the slide-line) | The only one that follows FEBio's path |
| Closure of a valve under pressure with leaflet contact | `"input"`, `"exact"`, with `reform_each_time_step` 0 if the input may be changed | 52 s and 47 s against 75 s; with the factors kept the counts varied by one step between runs |
| Shape enforcement (the FINESSE inputs) | `"input"` or `"newton"`; the input has no `tangent_scale` | 28 s against 31 s; the residual dominates |
| Small problems, gradient checks, tight tolerances | `"newton"`, `"exact"` | Quadratic convergence; the suite and the gradient checks are written against it |
| A tangent that is not symmetric, where the input asks for it | `"input"` with `qn_method` Broyden | As FEBio; on HLHS it is as fast as BFGS |
| A closure that does not converge with the exact tangent | either strategy, `"febio"` | What `tangent_scale` is for in FEBio: a stiffer tangent for the iteration. Not needed on the open mitral input, and not measured on a harder one |
| Models several times larger, where a factorization costs far more than an analysis | `"reuse"`, to be measured again there | Not faster at 45,000 unknowns |

### Repeatability from run to run

cuDSS's deterministic mode is set before the analysis and serves one right-hand side at a time, as the cuDSS team confirms for the route used here. Sums by many threads are rounded in an order that can vary on CUDA, so two runs of one input can differ in the last digits, and a decision at a threshold (a line search step, an update against `cmax`, the last iteration of a step) can then fall the other way. That is expected of parallel execution, and nothing here is verified by bitwise agreement: the tests compare results within stated tolerances, and counts with an allowance where a spread was measured. What follows is a measurement of how much runs differ and of two switches that reduce it, each at a cost, both off by default.

| Source | Switch | What it does |
| --- | --- | --- |
| Atomic sums in kernels: the residual of every term is scattered to the nodes with `wp.atomic_add` | Warp's deterministic mode, `wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN`, set before the kernels are compiled | The atomic writes are recorded, sorted and summed in a fixed order |
| The factorization and solve of cuDSS 0.8.0: 30 factorizations of one matrix gave 30 results that differ in the last digits | `cudss.DETERMINISTIC = True`, which sets `CUDSS_CONFIG_DETERMINISTIC_MODE` through nvmath-python's bindings | cuDSS's own deterministic mode |

Not sources: the inner products (`wp.utils.array_inner` is a reduction in a fixed order), the assembly of the structural matrix (a gather through the triplet map), and the host solvers.

| Case | Setting | Result | Cost |
| --- | --- | --- | --- |
| Suite `sh58` (105 dynamic steps, host solver), ten runs on CUDA | Neither | 433 to 437 iterations; ten different norms, spread 6.7e-5 | 1.49 s a run |
| | Warp's mode | 435 iterations in every run, which is FEBio's count; one norm | 2.21 s a run |
| The same, 400 runs on CUDA on December 1, 2026 (200 with each strategy) | Neither | 429 to 447 iterations in 105 steps; 400 different norms, up to 1.16e-4 from FEBio's, in the three groups below | |
| The same, 20 runs | Warp's mode | 435 iterations in every run; one norm, 7.1e-7 from FEBio's | |
| Closure, `"newton"`, three runs each | Neither (five runs) | Same counts; two values of the final norm, 1e-16 apart | 75.1 s |
| | cuDSS's mode | Same counts; two values | 89.5 s |
| | Warp's mode | Same counts; two values | 87.1 s |
| | Both (four runs) | One value | 100.6 s |
| Closure, `"input"` with the exact tangent, both (two runs) | | One value | 76.5 s against 52.2 s |
| HLHS, `"newton"`, cuDSS's mode (three runs) | | Same counts, one value | 34.0 s against 31.1 s |

So in these runs the final norm had a single value with both switches on (four runs and two runs), at a third to a half more time on the closure, and two values with either one alone. That is what was observed on one GPU with cuDSS 0.8.0, not something a test asserts. On these two application inputs the counts were the same from run to run without them, and on `sh58`, where they were not, Warp's mode alone settles them since its solver is on the host. The 400 runs of `sh58` show how far the last digits can carry in a long dynamic run. All ended in 105 steps and all converged at every step; by where the path first leaves the one of 435 iterations they fall into three groups. In 58 percent it is not before step 104, the count is 433 to 435 and the norm is within 4.0e-6 of FEBio's (on CPU: 434 iterations and 1.5e-6, the same in every run). In 40 percent step 102 takes one or two iterations fewer, the count is 429 to 434 and the norm is 2.9e-6 to 1.25e-5 away. In 3 percent (11 runs) step 88 or 92 takes five iterations where the others take four, most later steps take more as well, the count is 436 to 447 and the norm is 5.6e-5 to 1.16e-4 away. No single threshold is the cause: by step 88 two runs differ in the second or third digit of a step's first residual norm, with displacements equal to four digits, so the iteration at which `dtol` and `etol` are met, and whether the line search shortens an increment, fall either way. What a step leaves inside its tolerance is carried on by the dynamics. Each of these ends is the solution to the input's `dtol` of 1e-3, and the test's limits for this problem on CUDA are set from this measurement (24 iterations, 2.5e-4 on the norm; `tests/test_febio_suite.py`). A full-tier run failed on the earlier limits that day with a run of the third group, which the 30 runs behind those limits had not met. Two things had to be found on the way. Warp's mode needs a bound on the atomic writes of one thread where a kernel writes in a loop it cannot bound when compiling (`scatter_to_nodes` of the contact search, which writes to the nodes of a facet): `wp.config.deterministic_max_records = 8` gives it. And it refused one kernel as written, the stiffness of the sliding-elastic interface (`contact/sliding_elastic.py`), which adds into its own block slots with `+=`, so HLHS could not be run in Warp's mode (the next paragraph). The cost comes from sorting the records of every scattered sum; a gather over a node-to-element list, as Newton uses for contacts, would give the same repeatability for the residual without it, and is the form to prefer if repeatable runs become the rule.

**Every kernel compiles in Warp's mode** (December 16, 2026, Warp 1.20.1). Warp refuses a kernel in which one array both takes atomic sums and is written or read directly, since it reorders the atomic sums to the end of the kernel; `a[i] += x` on an array is an atomic sum. All the kernels of the package were compiled on a GPU with the mode on (each module that defines kernels at import, then the quick tier of every area, the comprehensive tier and the three inputs of the repeatability measurement). The mode refused five kernels when compiling them (the reduction's second appeared once its first was rewritten, since Warp reports one kernel of a module), and the backward pass of two more when a tape ran them (`element_pass` and `fill_pairs`; `count_pairs`, which a tape replays after `fill_pairs` with the same loop, was not reached and is kept off the tape with it), and nothing else:

| Kernel | What it did | Now | Slots |
| --- | --- | --- | --- |
| `elements/beam_domain.py`, `_stiffness` | zeroed the element's blocks, then `+=` into them at each integration point | for each block, the sum over the integration points in local 3x3 matrices, assigned once | owned: the element's own `(2 nodes)^2` blocks at `e (2 nodes)^2` |
| `elements/fiber_beam_domain.py`, `_stiffness` | the same, with the fiber section | the same | owned, the same layout |
| `contact/sliding_elastic.py`, `_stiffness` | zeroed the facet's 16 blocks, then `+=` into them at each integration point | for each column of blocks, the four blocks summed over the integration points in local matrices, assigned once | owned: the facet's 16 blocks at `16 f` |
| `assembly/reduction.py`, `_carry_residual` | `R_m += A_im R_i` by an atomic sum per link, reading `R` at the dependent entry | two kernels: one forms the term `A_im R_i` of each link, the next adds it by one atomic sum | shared: a master takes the terms of every link to it |
| `assembly/reduction.py`, `_spread` | `x_i += T_im x_m` by an atomic sum per link, reading `x` at the master | the same two kernels, with `T` and the roles of the entries exchanged | shared: a dependent entry takes the terms of every link from it |
| `elements/three_field_domain.py`, `element_pass` (backward) | zeroed the element's `gbar`, then added into it at each integration point; the backward pass then both changes and accumulates into the adjoint of `gbar` | `gbar` of the element summed in a local matrix, written once | owned: `gbar[e]` |
| `contact/search.py`, `count_pairs` and `fill_pairs` (backward) | on a tape, the adjoint of the pair enumeration sums into the adjoint of the points once per neighbor met in the hash grid, which the mode cannot bound (`deterministic_max_records`) | launched with `record_tape=False`: their outputs are integers, so their adjoint is zero | not a block: nothing of theirs is differentiated |

In the three stiffness kernels and `element_pass` a slot takes its terms in the order it took them before, and in the reduction each term is the same product added by the same atomic sum, so the numbers are the same; on CPU the end states of the cases in the test below, of the spun beam arm, of a fiber-beam arm and of five three-field cases were bitwise equal to those before the change. The slots of the three stiffness kernels belong to one element or facet: each thread writes the blocks at its own offset (`e (2 nodes)^2`, `16 f`), and the matrix gathers them afterwards through its triplet map (`BsrTripletMap`). In the reduction a master is never dependent (`Reduction` refuses it), so the entries the terms are read from are not those summed into, and forming the terms first changes no value. The terms are a new array at each call, with a gradient when the vector has one, so that a tape through `carry_residual` (a residual taped for a gradient or a tangent) carries the adjoint through them. The beam kernels recompute the frame of an integration point for each of their blocks, and the contact kernel the point and its gap for each column of four blocks, in place of a local matrix of the whole element (a 12x12 local matrix of float64 took 21 s to compile with its adjoint); what that costs is in the pull request of this change. The tests can run with the mode on: `FEBIO_WARP_TEST_DETERMINISTIC=1` (`tests/support.py`, off by default) sets it, with `deterministic_max_records = 8`, before the package's kernels are compiled; `tests/test_deterministic_kernels.py` compiles the modules of these kernels in the mode, and runs a small beam case, a small sliding-elastic case and a case with rigid nodes twice on one GPU with the mode on and compares the two end states bit for bit.

### What Warp and cuDSS offer for this, as surveyed

A reading of the Warp, Newton, nvmath-python and cuDSS sources, release notes and issue lists on November 28, 2026, for what bears on this solve: what is in the pinned releases (Warp 1.19.0, nvmath-python 1.0.1, cuDSS 0.8.0), what is in the Warp 1.20 release candidate and on its development branch, and what is proposed. It is our reading, with small probes on one GPU, and is open to correction by the people who maintain these libraries.

| What | Where | Use here |
| --- | --- | --- |
| `wp.utils.array_inner(a, b, out=)` | Warp 1.19.0 | Used: the inner products of a quasi-Newton solve stay on the device. On CUDA it is a CUB reduction, not an atomic sum: 300 repeats gave one value, where an `atomic_add` dot gave 40 to 115 different ones |
| `wp.utils.array_inner` on the current device, not that of its arrays | Warp 1.19.0 (listed as corrected in the 1.20 changelog) | Worked around: `solve_step` makes the system's device current |
| Deterministic execution, `wp.config.deterministic` (since 1.15.0) | Warp 1.19.0 | Tried, off by default: see "Repeatability from run to run" above. It covers atomic sums in kernels, which is what the residual assembly uses |
| `BsrTripletMap` with `bsr_set_from_mapped_values(reduction="gather")` | Warp 1.19.0 | Already used for the structural matrix; the gather is atomic-free and so repeatable |
| A gather kernel over a node-to-element list in place of atomic sums | Newton (`contact_gather.py`) | Not built. It would make the residual repeatable without the cost of the deterministic mode |
| CUDA graph capture of a fixed sequence of launches; `capture_while` for a loop on the device | Warp 1.19.0; Newton's Kamino runs a Gauss-Newton loop with line search this way | Not built. The pair loops of a solve are such a sequence, but they are under 5 percent of a closure (the timing tables above), so the gain would be small. `array_inner` allocates scratch per call and cannot sit inside a conditional body |
| A user-supplied operator as the preconditioner `M` of Warp's GMRES and CG | Warp 1.19.0 | Not used: `"cudss-reuse"` has its own GMRES around the cuDSS factors. Warp's would be the more maintainable route |
| cuDSS deterministic mode (`CUDSS_CONFIG_DETERMINISTIC_MODE`) | cuDSS 0.7.0 and later; nvmath-python 1.0.1 reaches it only through `nvmath.bindings.cudss` | Built as an option, off by default (`cudss.DETERMINISTIC`). Without it 30 factorizations and solves of one matrix gave 30 different results in the last digits |
| A user permutation with the partition tree of an earlier analysis (`CUDSS_DATA_USER_PERM`, `CUDSS_DATA_USER_ND_PARTITION_TREE`) | cuDSS 0.7.1 and later; in nvmath-python 1.0.1 only through the bindings | Tried in part: see below |
| The transpose solve; factors stored in single precision | cuDSS 1.0.0 through nvmath-python 1.1.0, both pinned | Reachable through the bindings' configuration. The adjoint uses the transpose solve (`cudss.transposed`); cuDSS's single-precision factors are not used, the ones here are a copy of this package's own ("FP32 factors") |
| A cuDSS adapter for Warp | Proposed in the Warp issue list (the request of November 2025 and a proposal of November 26, 2026), not scheduled | Would replace `cudss.py` |
| `KrylovSolve` for several right-hand sides, in-place Dirichlet projection, `tile_lu` | Warp 1.20 release candidate | None needed; the pin moves as `docs/WARP_ALIGNMENT.md` says |
| `warp.fem.bind()`: residual and tangent from one energy integrand | Warp development branch | For the `warp.fem` domains, later |
| A quasi-Newton strategy, a line search, a sparse direct solver, multigrid | Not found in Warp or Newton | Ours to write, as this section does |

**The user permutation, tried.** On eight successive tangent patterns of the mitral closure (44,646 unknowns, 2.36 million nonzeros, each pattern a few hundred nonzeros from the one before), the permutation of the previous analysis was read through the bindings and given to the next as `CUDSS_DATA_USER_PERM`. It was accepted and the solves were right to 5e-15. It did not help by itself: the analysis took about 114 ms against 87 ms without it, the factorization 38 ms against 24 ms, with 4 percent more fill. cuDSS's notes pair the user permutation with a user partition tree, which is what keeps its parallel structure; a first attempt to read the tree of an analysis through the bindings returned an invalid-value status, and it was left there. So what nvmath-python 1.0.1 exposes is enough to try the route, and the part tried is not sufficient.

### A solver of one's own

`warp_linear.register(name, factory)` adds a linear solver by name from outside the package, as FEBio's kernel takes
a `LinearSolver` class by name (`REGISTER_FECORE_CLASS` with `FELINEARSOLVER_ID`; NumCore.cpp registers "pardiso"
and "fgmres" that way, and a plugin registers its own). `factory(A, columns)` factors the matrix and returns a
`Factors` with `_back_solve` (and `_back_solve_many` where its library takes several right-hand sides). The name is
then accepted by `factor`, `solve`, `check_available`, `run(linear_solver=...)` and the gradients, and the Newton
strategies factor it once and back-solve. "auto" never resolves to it, `nonlinear="reuse"` refuses it, and a run
file reaches it only in a process that has imported the module that registers it. The
use: a direct solver, a precision or a reuse policy that a user wants to try on their own models, without a change
to this package. `tests/test_linear_solvers.py`, `Register`, checks a registered SciPy
LU against "direct" on a matrix and through a run of `references/small_meshes/hex_block.feb`.

A run's `factor_dtype` and `refine` are choices of the cuDSS methods and do not reach a registered solver, so its
precision is its own. The factory may declare it in two attributes, `factor_dtype` and `refine`
(`warp_linear.registered_precision`; a refinement not declared follows the precision, as in a run), and the run's
line on its linear solve names what it declares, "(as the registered solver declares)"; without them the line says
"the registered solver's own precision (not declared)" rather than the run's FP64. A registered solver that keeps
cuDSS solvers of its own with `refine="auto"` drops those that fell back to FP64 factors in an optional
`drop_fallen_back()` of its factory, which every run calls at its start beside the drop of the package's own
(`warp_linear.cudss_factors`). The hook was chosen over a rule that such a solver refuse "auto": it is four lines,
and without it a kept solver that fell back would start the next run on FP64 factors while its key says FP32.
`tests/test_linear_presets.py`, `Registered`, checks both with a stand-in that declares FP32 factors.

## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| L1 | Order of work | (a) Measure `FSAI` and block Jacobi first. (b) Ask the Warp team about a direct solver first | (a), with cuDSS tried alongside (measurement 7) since it was suggested in review. Point 6 of the run path note is then asked with data. As it went: cuDSS was tried first, `FSAI` was run once, and the preconditioners were not studied (section 6). Still open | MJ, then Warp team |
| L2 | Iterative or direct at application size | (a) Preconditioned Krylov. (b) A factorization on the device: cuDSS (section 4), or Newton's Kamino routines. (c) A host direct solver as a stopgap | Decide from the measurements below and the Warp team's advice. For (b) we would start with cuDSS, as suggested. Built so far: (c) as the default of a run (`direct`, a sparse LU on the host) and (b) with cuDSS as an optional solve; (a) is not measured at application size. Still open | Warp team, Ryan |
| L3 | Symmetry | (a) Follow the solver's `symmetric_stiffness` setting. (b) Always general | (a) for Newton. The adjoint solve is general in either case (L5). Measured December 4, 2026 on two valve inputs that set `symmetric_stiffness` 1 ([cudss_settings.md](cudss_settings.md)): Newton's matrices symmetric to round-off and positive definite throughout; cuDSS's `SYMMETRIC` type with the `LOWER` view gives the same Newton path, a factorization 17 to 27 % faster and a run 4 to 8 % faster on a Tesla P100 (cuDSS 0.8.0.10). Measured, not adopted: the general type is kept for Newton as for the adjoint, whose matrix is not symmetric | Steve |
| L4 | Indefinite tangents | (a) Rely on mass and damping. (b) Use methods that do not need a positive definite matrix. (c) A tension-only chord (decision C1) | Measure on a leaflet patch with slack trusses | Steve, Warp team |
| L5 | The adjoint solve | It uses the transpose of the exact tangent. With a follower pressure on a surface with free edges that matrix is not expected to be symmetric, even where Newton's is | With an iterative solver: GMRES or BiCGSTAB, with the preconditioner built from Newton's matrix. With cuDSS: its transpose solve on the factors of the exact tangent, or Newton's factors as the preconditioner where the two tangents differ (section 4). The first is built (December 20, 2026, section 6) | Warp team |
| L6 | Quasi-Newton | (a) Implement BFGS as FEBio. (b) Stay with full Newton | (a) is built as the choice `nonlinear="input"` (section 6). The material tangent is a choice of its own, `material_tangent`. Taken December 1, 2026 for the strategy, on Steve Maas's proposal (issue 70): `nonlinear="input"` is the default, so that an input's solver settings are followed unless a run asks otherwise, and `"newton"` and `"reuse"` stay as values. Taken the same day for the tangent, on his answer in the same issue: `material_tangent="febio"` is the default, so that a `tangent_scale` the input states is applied (1 where it states none), and `"exact"` stays as a value. The measurements of section 6 stand: on the valve closure `"input"` with the exact tangent is the fastest and with FEBio's tangent the slowest, which is why a model of our own sets `tangent_scale` to 1 | Steve, MJ |

## 8. Measurements to make

Recommended as the first code after these notes. Each is small. Cases from the FEBio test suite are used where one fits.

| # | Question | Case | Measure |
| --- | --- | --- | --- |
| 1 | Does `FSAI` or block Jacobi change the iteration count on thin shells ? | Suite `sh11` (2,048 quad4 shells, isotropic elastic, static, nodal force) | Iterations and time per solve, CPU, against `diag` and the host direct solve |
| 2 | How much does dynamics help ? | The same as a dynamic step at dt 1e-4 with the leaflet density | The same |
| 3 | Does it hold on the GPU ? | The same two cases on a GPU | Time per Newton iteration, split into update, assembly, solve |
| 4 | What does contact do to it ? | `sh_self_contact_fold`, now that contact is a term; not yet measured with an iterative solve | Iterations with and without contact blocks in the preconditioner |
| 5 | What do slack trusses do to it ? | A quad4 patch with a branched truss network ([trusses_and_springs.md](trusses_and_springs.md)) | Whether CG with `FSAI` still converges; the smallest eigenvalue on a small case |
| 6 | What does the adjoint solve cost ? | The pressure gradient case of the run path at patch size | Iterations of the transpose solve against the forward solve |
| 7 | How does a factorization on the device compare ? | `sh11` and the pressure gradient case with cuDSS on a GPU | Time for analysis, factorization and solve against the best iterative result; the transpose solve reusing the factors |

A rough expectation for question 2, not a result: at dt 1e-4 with `rhoi` 0 the mass term is scaled by alpha_m/(beta dt^2) = 2e8, against a leaflet density of 1.04e-6 in the input's units. Whether that dominates the bending stiffness of a 0.4 thick shell at this mesh size is what the measurement would show.

## 9. Reserved

- Algebraic multigrid. Warp has none; an external library would be a new dependency.
- Arc-length control (`arc_length` is 0 in both inputs).
- Partial assembly. Decided against on November 24; see [assembly.md](assembly.md) for what would reopen it.

## 10. Depends on

3x3 blocks and the fixed structural pattern (run path, section 4), and the own-matrix proposal for contact in [contact_in_run.md](contact_in_run.md).
