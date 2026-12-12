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
threads; mkl_dss 3–7% faster than pardiso. The reported GPU runs
(8.9–22.9 s) are 9–22x faster than 198.6 s, not 650–1,100x; FEBio-Warp's
smooth contact takes 811 iterations against FEBio's 7,402, and no GPU run
with `contact="febio-4.13"` exists.

P2Prolapse (`mitral_p2prolapse.feb`; `<laugon>PENALTY</laugon>` must be
written `0` for FEBio 4.13, see `docs/design/deviations.md`): mkl_dss at
64 threads ends in error at t = 0.0162 of 0.02 after 1,193 s. Set aside.

## Open items (none started)

- P2Prolapse pardiso rerun.
- GPU mirror run of Parametric_Mitral with `contact="febio-4.13"`.
- MKL prototype: parallel material update, scatter, residual.
- Issue 96 drafts 5 and 6; note to Steve.
- Diagnostic with the official FEBio Linux binary.
