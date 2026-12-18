# Handoff: CPU/GPU FEBio benchmarks and valve CPU baselines (2026-12-18)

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
- `febio_cuda_backend.zip`: FEBioCUDA is private; never commit or post it,
  nor details of its code.
- On the desktop: a clone of the plugin's repository at
  `C:\Users\jeffw\FEBioCUDA`, and the changed and new files side by side in
  `Documents\FEBioCUDA_prototype\`.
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

### Parametric_Mitral, December 13: FEBio GPU backend

The FEBio GPU backend (private FEBioCUDA plugin, `-backend=cuda`, cuDSS) on
the input of row 2 (`tangent_scale` 1), with some plot variables and the
logfile block removed from the input (listed in the pull request below).

| | FEBio CPU, EPYC 64 threads (row 2) | FEBio GPU backend, H200 (14 CPU cores) |
|---|---|---|
| Steps / iterations | 191 / 2,557 | 191 / 2,557 |
| Step retries | 5 | 5 |
| Wall time | 72.4 s | 34.1 s (mean of 33.9, 34.4) |
| Linear solver | 27.0 s (MKL DSS) | 19.7 s (cuDSS) |
| Model update | 23.2 s | 2.7 s |
| Stiffness + residual | 13.3 s | 1.6 s |
| Stiffness re-formation | 4.5 s | 5.4 s |

- Displacements at all 192 plot states match row 2 within 1.3e-7 % of the
  largest. cuDSS in single precision: 32.8 s. A100 (double): 39.4 s.
- 2.1x faster than row 2 with the same algorithm, and faster than FEBio-Warp
  on the same H200 (row 4, 44.0 s).
- The input needed two additions to the plugin (private repository; the
  details are there, not here): linear trusses and step retry. Pull request
  #1 of both was closed without merging at Steve's request, because step
  retry needs a different design. The truss alone (pull request #2) was
  reworked by Steve and merged into main on December 14. Step retry is not
  in main: until Steve's redesign, this model only finishes with the local
  step-retry commit on top of main (branch `JeffWeissUT/cuda-rewind`,
  pushed to the plugin repository). The old GitHub branch `JeffWeissUT/cuda-truss-rewind` has the
  earlier truss version and is out of date.
- December 14 rerun with main (Steve's truss) plus the step-retry commit,
  H200 on spartacus-12 (job 336795): small truss tests static and dynamic
  identical to the CPU; Parametric_Mitral 191 / 2,557, 5 retries, same
  result as the CPU (1.3e-7 %), 32.4 s (32.3, 32.5), now 2.2x faster than
  row 2.
- On SCI the plugin `cbuild/lib/libFEBioCUDA.so` is built from the local
  branch `local-rewind-main` of `~/febio_bench/FEBioCUDA` (main, the Linux
  build fixes and step retry). Earlier builds: `libFEBioCUDA_orig_475dad3.so`
  (before the additions) and `libFEBioCUDA_truss_prototype.so` (Dec 13,
  local commit on `local-truss-prototype`). Job scripts in
  `~/febio_bench/valves/slurm/` on SCI only (`valve_gpu_main.sh`,
  `valve_gpu_truss.sh`, `retest.sh`, `compare_xplt.py`).

### Parametric_Mitral: Steve's potential-contact rework (reported by 2026-12-18)

From Steve's emails to Jeff and Matt; reproduced on SCI on December 18
(next section).

- FEBio dev: potential contact reworked to behave much like FEBio-Warp's
  smooth tier. Input changes on top of the published Parametric_Mitral:
  `tangent_scale` 1; in the potential contact `w_tol` 0 (FEBio-Warp has no
  such test), `R0_min` 0.75 (matches FEBio-Warp), `integration_rule` 1
  (higher-order rule in place of FEBio-Warp's adaptive integration).
  Result: 121 steps / 827 iterations, against 191 / 2,557 (row 2) before
  the rework and 130 / 811 for FEBio-Warp smooth (row 5). The update is on
  FEBio dev.
- FEBioCUDA: the contact changes were committed to the plugin. Steve then
  added an initial implementation of restarts (step retry) for selected
  features on the CUDA backend, his design in place of our
  `JeffWeissUT/cuda-rewind` commit. With it the model runs on the GPU
  backend with convergence statistics identical to the CPU run.
- Steve's timings, RTX 2080: FEBioCUDA 36 s; FEBio-Warp 57 s (without
  kernel compilation and startup); FEBio dev 98 s (8 OpenMP threads).

### Parametric_Mitral, December 18: Steve's rework on SCI

FEBio `cuda` branch `5a0c683a0` and FEBioCUDA main `3dfc5eb` (both
December 17, no local commits), built in their own trees on SCI
(`~/febio_bench/FEBio-1217`, `FEBioCUDA-1217`, install in
`febio-install-1217`; `slurm/build_1217.sh`). The Dec 12–14 builds are
untouched. Input: the published one with Steve's four changes.
`slurm/valve_steve_cpu.sh` (whole EPYC 9755 node, mkl_dss, job 340612) and
`slurm/valve_steve_gpu.sh` (H200 on spartacus-12, cuDSS double, job 340613);
results in `~/febio_bench/valves/results/steve_cpu_spartacus-4_340612` and
`steve_gpu_spartacus-12_340613`. All with the exact material tangent:

| Code, hardware | Contact | cuDSS | Steps / iterations | Wall s |
|---|---|---|---|---|
| FEBio Dec 17, EPYC 64 threads | Steve's new potential | (MKL) | 121 / 827 | 26.6 (27.6, 25.6) |
| FEBio Dec 17, EPYC 8 threads | Steve's new potential | (MKL) | 121 / 827 | 43.0 |
| FEBio GPU backend Dec 17, H200 | Steve's new potential | plain | 121 / 827 | 15.8 (16.3, 15.4) |
| FEBio-Warp, H200 (row 5) | smooth | plain (r0) | 130 / 811 | 14.1 |
| FEBio-Warp, H200 (Dec 12) | smooth | lazy | 130 / 811 | 10.1 |
| FEBio-Warp, H200 (row 4) | FEBio, fixed | plain (r0) | 191 / 2,595 | 44.0 |
| FEBio dev, EPYC 64 threads (row 2) | FEBio, fixed | (MKL) | 191 / 2,557 | 72.4 |
| FEBio GPU backend, H200 (Dec 14) | FEBio, fixed | plain | 191 / 2,557 | 32.4 |

- Steve's 121 / 827 reproduced exactly on CPU and GPU; 6 retried steps in
  every run, the GPU run with Steve's restarts. GPU vs CPU displacements
  within 8e-9 % of the largest at every state; 8 vs 64 threads 1e-12 %.
- FEBio CPU 64 threads: linear solver 11.3 s, model update 5.3 s
  (23.2 s before), stiffness 3.8 s, residual 2.2 s. GPU backend: linear
  solver 8.7 of 15.3 s, model update 0.9 s, stiffness 0.7 s, 143
  reformations.
- The rework made FEBio 2.7x faster on the CPU and 2.1x on the GPU. On the
  H200 the GPU backend is nearly even with FEBio-Warp at the same cuDSS
  setting (15.8 against 14.1 s); FEBio-Warp's lead is mostly lazy analysis
  (10.1 s, 1.6x), which the GPU backend's linear-solver share suggests it
  could gain too. GPU over 64 EPYC cores: 1.7x (2.2x before).
- "Plain" cuDSS: new analysis on every contact-pattern change (Matt's "r0");
  "lazy": `cudss-lazy`. The FEBio-Warp rows are from December 12, not rerun.

### Parametric_Mitral, December 18: profile of the FEBio GPU backend

Why the GPU is only 1.7x the 64-thread EPYC. `slurm/valve_steve_nsys.sh`
(job 340618, H200): the same run with `slurm/cudss_phase_shim.c` preloaded
(times each `cudssExecute` by phase, NVTX ranges; no change in run time:
15.3 s), then under Nsight Systems 2024.5. Results and `pm.nsys-rep` in
`~/febio_bench/valves/results/steve_nsys_spartacus-12_340618`.

Section speedups, CPU 64 threads → GPU: linear solver 11.3 → 8.7 s (1.3x);
reforming stiffness 2.0 → 3.1 s (0.65x); model update 5.3 → 0.95 s,
stiffness 3.8 → 0.73 s, residual 2.2 → 0.22 s, serialization 1.7 → 0.25 s
(5–10x). The element-loop parts are 13 % of the GPU run.

| cuDSS phase | Calls | Total s | ms per call |
|---|---|---|---|
| Analysis | 149 | 6.64 | 44.6 |
| Factorization | 149 | 0.76 | 5.1 |
| Solve | 841 | 0.52 | 0.6 |

- A new analysis before every factorization (143 reformations + 6 retried
  steps): 78 % of the linear solver. The plugin calls the analysis in
  `PreProcess`, which FEBio runs on each matrix rebuild. FEBio-Warp on this
  model: 87 analyses for 167 factorizations plain, 31 lazy (Matt's
  `av_valve_speed.pdf`).
- cuDSS analysis kernels are about 2.7 s of the 6.6 s; the rest is host
  work, most likely the reordering (not shown by the profile).
- Factorization and solves together are 1.3 s: too little work for the
  H200 at 30,462 unknowns. Total kernel time about 6 s of 15.3 s (GPU busy
  ~40 %).
- Reforming stiffness: about 15,300 `cudaMalloc`, 12,400 `cudaHostAlloc`,
  35,000 synchronous `cudaMemcpy` in the run, about 100 allocations of each
  kind per reformation; likely why that step is slower than on the CPU
  (FEBio's sections are not marked in the profile, so an inference).
- Estimate: lazy analysis at FEBio-Warp's 31 calls would save about 5.3 s,
  about 10 s in all, 2.7x the 64-thread EPYC. MKL on the CPU likely pays a
  reordering per reformation too and would gain from the same change.

P2Prolapse (`mitral_p2prolapse.feb`; `<laugon>PENALTY</laugon>` must be
written `0` for FEBio 4.13, see `docs/design/deviations.md`): mkl_dss at
64 threads ends in error at t = 0.0162 of 0.02 after 1,193 s. Set aside.

## Open items

- For Steve, from the profile: lazy cuDSS analysis in the FEBio GPU
  backend (new analysis only when the pattern changes, or only when a new
  contact block has a nonzero value), reuse of device and pinned-host memory
  across reformations, and fewer pattern changes (a margin on the pair list).
- Rerun FEBio-Warp smooth on the H200 the same day as the FEBio runs, for a
  like-for-like table.
- Step retry on the GPU backend: Steve's restarts confirmed on
  Parametric_Mitral (December 18); `JeffWeissUT/cuda-rewind` and
  `local-rewind-main` on SCI can be retired.
- P2Prolapse pardiso rerun; P2Prolapse with `tangent_scale` 1.
- FEBio mirror of the smooth tier and the R0 analysis rule (Steve's rework
  covers part of it; check which of these remain):
  per-point-pair exclusion without the normal test, points by facet size,
  a margin on the pair list, the R_out step rule, analysis only on a new
  pattern in `FENewtonSolver::ReformStiffness`, threaded
  `FEContactPotential::LoadVector`. The table for Steve is
  `Documents\Smooth_contact_FEBio_steps.pdf` on the desktop.
- Threaded Warp CPU launches and real CPU atomics (a patched Warp) for a
  FEBio-Warp CPU mirror.
- MKL prototype: parallel material update, scatter, residual.
- Issue 96 drafts 5 and 6; note to Steve.
- Diagnostic with the official FEBio Linux binary.
