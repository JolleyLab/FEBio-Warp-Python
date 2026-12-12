# Handoff: CPU/GPU FEBio benchmarks and valve CPU baselines (2026-12-12)

State of the work, so it can continue on another machine.

## Branches

- `JeffWeissUT/cpu-gpu-febio-benchmarks` (this one): benchmark pilots, Slurm
  scripts for the SCI cluster (`slurm/`), meeting summary (`meeting/`).
- `JeffWeissUT/mkl-host-solver`: prototype MKL PARDISO host solver for
  FEBio-Warp CPU (`src/febio_warp/solvers/linear/mkl_pardiso.py`, linear
  methods `mkl` / `mkl-sym`) and opt-in threaded element assembly
  (`src/febio_warp/parallel_cpu.py`, env `FEBIO_WARP_CPU_THREADS`). Based on
  main at 975b445. A prototype: not for merging as is. On this machine it was a
  git worktree at `C:\Users\jeffw\FEBio-Warp-main`
  (`git worktree add ../FEBio-Warp-main JeffWeissUT/mkl-host-solver`).

## Not in git (copy separately)

- `files from Matt 121026/` (the collaborators' PDFs), `FEBio gpu*/` folders.
- `febio_cuda_backend.zip`: FEBioCUDA is private; never commit or post it.
- Claude Code transcript and memory:
  `%USERPROFILE%\.claude\projects\C--Users-jeffw-FEBio-Warp-Python\`.
  `claude --resume` finds it only if the repo is at the same path.
- SSH: `~/.ssh/id_ed25519_sci` and the `Host sci` entry
  (compute.sci.utah.edu); the SCI VPN must be up.

## SCI cluster

- Work tree `~/febio_bench` (scripts in `scripts/`, valve inputs and results in
  `valves/`). Login shell is tcsh: use `ssh sci 'bash -l -s' <<'EOF' ... EOF`.
- No heavy compute on the login node; Slurm account `common`.
- Best CPU: general-cpu EPYC 9755 (spartacus-4..7), `--constraint=epyc_bergamo
  --exclusive --cpus-per-task=128 --mem=0`.
- H200: spartacus-12, `--gres=gpu:nvidia_h200:1 --cpus-per-task=14` (14 CPUs
  per GPU is the limit). H200 NVL / A800: `--partition=preempt-gpu
  --qos=preemptible`.
- Timed runs: one per exclusive node, never two on a node.

## Results

### Cube benchmarks (neo-Hookean, 48^3)

See `meeting/meeting_summary_2026-12-10.md`. H200: FEBio GPU 6.2 s BFGS,
13.1 s full Newton (double); FEBio-Warp main GPU 8.4 s / 19.1 s; FEBio CPU on
the EPYC 9755 at 64 threads 24.5 s / 56.0 s.

MKL prototype on the EPYC (64 threads, `iparm[7]=1`, `iparm[23]=10`, threaded
assembly): 48^3 BFGS 38.5 s, full Newton 83.8 s (FEBio CPU 24.5 / 56.0 s).
Remaining serial parts: material update, triplet scatter, residual (proposed,
not done).

### Valve CPU baselines (FEBio 4.13, EPYC 9755)

The collaborators' Parametric_Mitral CPU baseline was skyline, 1 thread:
9,720 s. FEBio's skyline solver (`FECore/colsol.cpp`) is serial.

Parametric_Mitral (model repository project 153), `slurm/valve_cpu.sh`, total
wall time in s (linear solver time):

| Threads | mkl_dss | pardiso |
|---|---|---|
| 8 | 374 (103) | 384 (115) |
| 16 | 266 (92) | 283 (108) |
| 24 | 236 (90) | 250 (104) |
| 32 | 215 (87) | 230 (101) |
| 48 | 202 (89) | 217 (103) |
| 64 | 198.6 (91) | 211 (103) |
| 128 | 202 (102) | 213 (113) |

All runs: 598 steps, 7,402 iterations, normal termination; displacement
matches the stored reference to 0.06% of the largest. Plateau at 48–64
threads; mkl_dss 3–7% faster than pardiso.

### Parametric_Mitral, December 12: FEBio and FEBio-Warp, CPU and GPU

FEBio dev `a42d64dbd` (has Steve's contact fix `95d1998a`) on a whole EPYC
9755 node, mkl_dss, 64 threads (`slurm/valve_cpu.sh`); FEBio-Warp main
`975b445` on one H200 of spartacus-12, 14 host cores, cuDSS with a new
analysis only when the pattern changes, Matt's "R0" (`slurm/valve_gpu.sh`,
`slurm/valve_gpu_exact.sh`). Rows 6–7 are from Matt's reports.

| # | Code, hardware | Contact law | Material tangent | Steps / iterations | Wall s |
|---|---|---|---|---|---|
| 1 | FEBio dev, EPYC 64 threads | FEBio, fixed | scaled x10 | 598 / 7,402 | 198.6 |
| 2 | FEBio dev, EPYC 64 threads | FEBio, fixed | exact | 191 / 2,557 | 72.4 |
| 3 | FEBio-Warp, H200 | FEBio, fixed | scaled x10 | 598 / 7,402 | 107.5 |
| 4 | FEBio-Warp, H200 | FEBio, fixed | exact | 191 / 2,595 | 44.0 |
| 5 | FEBio-Warp, H200 | smooth | exact | 130 / 811 | 14.1 |
| 6 | FEBio-Warp, RTX PRO 6000 (Matt) | smooth | exact | 130 / 811 | 13.1 |
| 7 | FEBio-Warp, P100 / RTX 8000 (Matt) | smooth | exact | 130 / 811 | 22.9 / 20.3 |

- "FEBio, fixed": FEBio's contact potential after `95d1998a` (reference
  weights); FEBio-Warp `contact="febio-dev"` (`--preset febio`). "Exact":
  `tangent_scale` 1 on the Lee-Sacks leaflets (FEBio), `--material-tangent
  exact` (FEBio-Warp); the published input has 10, which multiplies `c0` in
  the tangent only (`FEIsotropicLeeSacks`).
- With the same law and tangent the two codes take the same path: rows 1
  and 3 identical (and 1,113 reformations each), rows 2 and 4 within 1.5%.
  Rows 1–4 match the stored reference to 0.06% of the largest displacement;
  rows 3–4 the chord forces to 0.5%.
- Algorithm matched, the H200 is 1.6x (row 4/2) and 1.8x (row 3/1) faster
  than 64 EPYC cores. Most of FEBio-Warp's speed is the smooth contact.
- H200 smooth `cudss-lazy`: 10.1 s (median of 2; a first run, 28.3 s,
  compiled kernels the warm-up had not).

Other runs the same day:

- FEBio, single-precision mkl_dss (FEBio `101d2b039`, `mkl_dss32` in
  `valve_cpu.sh`), published input: 187.8 s, same counts (linear solver
  84 s against 91 s).
- FEBio with `w_tol` 0 and `R0_min` 0.75 (as near the smooth tier as FEBio's
  parameters go): 548 / 13,720, 729.6 s; adding `tangent_scale` 1: 278 /
  5,282, 383.4 s. Slower: more pairs, about 3 residual evaluations per
  iteration, and the contact force loop is serial at `95d1998a` (its `omp`
  pragma is commented out).
- FEBio-Warp on the EPYC (`valve_warp_cpu.sh`, branch
  `JeffWeissUT/mkl-host-solver`, "mkl", smooth): 130 / 811, 121 s with
  `--timing`; MKL 19 s, assembly 48.5 s, residual 34.4 s, output 17.1 s,
  Warp kernels on one thread.

P2Prolapse (`mitral_p2prolapse.feb`; `<laugon>PENALTY</laugon>` must be
written `0` for FEBio 4.13, see `docs/design/deviations.md`): mkl_dss at
64 threads ends in error at t = 0.0162 of 0.02 after 1,193 s. Set aside.

## Open items (none started)

- P2Prolapse pardiso rerun; P2Prolapse with `tangent_scale` 1.
- FEBio mirror of the smooth tier and the R0 analysis rule (items in the
  chat of December 12: pair rule of `R0_min`, points by facet size, a
  margin on the pair list, the R_out step rule, analysis only on a new
  pattern in `FENewtonSolver::ReformStiffness`); prototype here, Steve to
  decide.
- Threaded Warp CPU launches and real CPU atomics (a patched Warp) for a
  FEBio-Warp CPU mirror.
- MKL prototype: parallel material update, scatter, residual.
- Issue 96 drafts 5 and 6; note to Steve.
- Diagnostic with the official FEBio Linux binary.
