# FEBio vs FEBio-Warp linear solver benchmarks (pilot)

Exploratory timing comparisons between FEBio 4 and FEBio-Warp on CPU and GPU, made
before the assembly and solver design notes are written. The test problem is the
`fem_solid` pilot scaled up: a 10 mm cube of trilinear hexahedra (n³ elements,
n = 16 to 80), isotropic linear elasticity (E = 1 MPa, ν = 0.3), with the affine
displacement u = (0.001 X, −0.0002 Y, 0.0003 Z) prescribed on every boundary node, so
the exact solution is known. Every run is checked against it.

This is a linear, well-conditioned problem. Nonlinear materials, near-incompressibility
and contact will change the per-element cost, the conditioning and the matrix
structure, so these ratios should be measured again once those exist.

## Setup

- Workstation: Intel Xeon w7-2495X (24 cores), 128 GB RAM; NVIDIA RTX A4500 (20 GB,
  FP64 at 1/64 of the FP32 rate), driver 582.99 / CUDA 13.0; Windows 11.
- FEBio 4.13.0.45815f0c0 (CG solver calling `mkl_sparse_d_mv`), `OMP_NUM_THREADS` and
  `MKL_NUM_THREADS` set to 24.
- FEBio-Warp: Warp 1.20.0, Numba 0.68.1 (CPU assembly), Intel MKL 2026.2 (CPU solvers),
  cuDSS 0.8 through nvmath-python 1.0.1 (GPU direct solver), 24 CPU threads. The
  repository pins Warp 1.19.0; these runs used 1.20.0, which fixes Warp's slow CPU CG
  (NVIDIA/warp#2242). Install it with `pip install warp-lang==1.20.0` to reproduce them.
- Times are medians of 3 runs after a warm-up (kernel compilation excluded). Totals are
  assembly + linear solve + residual evaluation(s); FEBio's are its "reforming stiffness"
  + "time in linear solver" + "evaluating residual" (its own "solve time" is higher).

## Systems and configurations

FEBio keeps prescribed DOFs as equations: their rows and columns stay in the sparsity
pattern as stored zeros, with 1 on the diagonal (352,947 equations and 13.9M stored
nonzeros at 48³, all DOFs). FEBio-Warp normally solves the reduced system of free DOFs
only (311,469 equations, 12.2M nonzeros at 48³). Both give the same free-node solution.

| Configuration | System | Linear solve |
|---|---|---|
| FEBio `cg` / `mkl_dss` | FEBio's (all DOFs) | MKL RCI CG on symmetric lower-triangle CSC / MKL DSS, indefinite |
| CPU mirror | FEBio's (all DOFs) | Exactly as FEBio: same storage, CG driver or DSS settings |
| CPU optimized (CG) | Reduced | Full 3×3-block MKL product, plain CG loop |
| CPU FP64 (direct) | Reduced | MKL DSS, indefinite (as FEBio) |
| GPU FP64 | Reduced | Warp CG on full 3×3 blocks / cuDSS symmetric indefinite |
| Mixed (CPU or GPU) | Reduced (mirror: FEBio's) | FP32 matrix and factorization or CG, FP64 residual, correction steps to the same 1e-10 tolerance |

CG stops at a relative residual of 1e-10 everywhere (FEBio `tol` = 1e-20, because its
MKL RCI CG tests squared norms). FEBio's direct solvers hardcode the indefinite
factorization (`MKL_DSS_INDEFINITE`, PARDISO `mtype = -2`), so the Warp direct runs use
it too; Cholesky would be 2–13% faster at 64³ (see `results/`).

## CG results

**FEBio vs FEBio-Warp CPU** (speedup vs FEBio)

| Mesh (free DOFs) | FEBio `cg` | CPU mirror | CPU optimized | CPU mixed |
|---|---|---|---|---|
| 16³ (10,125) | 0.034 s | 0.024 s (1.4x) | 0.012 s (2.8x) | 0.016 s (2.1x) |
| 32³ (89,373) | 0.46 s | 0.37 s (1.2x) | 0.082 s (5.6x) | 0.11 s (4.1x) |
| 48³ (311,469) | 2.03 s | 1.77 s (1.1x) | 0.81 s (2.5x) | 0.56 s (3.6x) |
| 64³ (750,141) | 6.11 s | 5.35 s (1.1x) | 2.78 s (2.2x) | 2.13 s (2.9x) |
| 80³ (1,479,117) | 14.4 s | 12.7 s (1.1x) | 7.07 s (2.0x) | 5.21 s (2.8x) |

**FEBio-Warp CPU baseline vs mixed precision and GPU** (speedup vs CPU optimized FP64)

| Mesh (free DOFs) | CPU FP64 (baseline) | CPU mixed | GPU FP64 | GPU mixed |
|---|---|---|---|---|
| 16³ (10,125) | 0.012 s | 0.016 s (0.8x) | 0.010 s (1.2x) | 0.013 s (0.9x) |
| 32³ (89,373) | 0.082 s | 0.11 s (0.7x) | 0.068 s (1.2x) | 0.054 s (1.5x) |
| 48³ (311,469) | 0.81 s | 0.56 s (1.4x) | 0.26 s (3.1x) | 0.20 s (4.1x) |
| 64³ (750,141) | 2.78 s | 2.13 s (1.3x) | 0.75 s (3.7x) | 0.56 s (5.0x) |
| 80³ (1,479,117) | 7.07 s | 5.21 s (1.4x) | 1.72 s (4.1x) | 1.78 s (4.0x)* |

\*At 80³ the GPU mixed run missed the tolerance after 2 correction steps by 5% and ran
a third; about 1.2 s with 2 steps (estimate).

**CG linear solve, FEBio vs the mirror on FEBio's own system** (same iteration counts)

| Mesh | CG iterations | FEBio | Mirror | Mirror / FEBio |
|---|---|---|---|---|
| 16³ | 63 | 0.022 s | 0.015 s | 0.67 |
| 32³ | 126 | 0.34 s | 0.31 s | 0.89 |
| 48³ | 187 | 1.64 s | 1.58 s | 0.96 |
| 64³ | 248 | 5.04 s | 4.91 s | 0.98 |
| 80³ | 308 | 12.0 s | 11.9 s | 0.99 |

## Direct solver results (indefinite factorization)

**FEBio vs FEBio-Warp CPU** (all MKL DSS; speedup vs FEBio)

| Mesh (free DOFs) | FEBio `mkl_dss` | CPU mirror FP64 | CPU mirror mixed | CPU FP64 | CPU mixed |
|---|---|---|---|---|---|
| 16³ (10,125) | 0.21 s | 0.080 s (2.6x) | 0.078 s (2.6x) | 0.058 s (3.6x) | 0.055 s (3.7x) |
| 32³ (89,373) | 1.34 s | 0.95 s (1.4x) | 0.68 s (2.0x) | 0.71 s (1.9x) | 0.54 s (2.5x) |
| 48³ (311,469) | 13.1 s | 10.6 s (1.2x) | 4.90 s (2.7x) | 8.54 s (1.5x) | 4.19 s (3.1x) |
| 64³ (750,141) | 77.6 s | 63.5 s (1.2x) | 27.8 s (2.8x) | 51.0 s (1.5x) | 22.8 s (3.4x) |

**FEBio-Warp CPU baseline vs mixed precision and GPU** (reduced system; speedup vs CPU FP64)

| Mesh (free DOFs) | CPU FP64 (baseline) | CPU mixed | GPU FP64 | GPU mixed |
|---|---|---|---|---|
| 16³ (10,125) | 0.058 s | 0.055 s (1.05x) | 0.087 s (0.67x) | 0.069 s (0.84x) |
| 32³ (89,373) | 0.71 s | 0.54 s (1.31x) | 1.06 s (0.67x) | 0.45 s (1.59x) |
| 48³ (311,469) | 8.54 s | 4.19 s (2.04x) | 8.97 s (0.95x) | 2.15 s (3.97x) |
| 64³ (750,141) | 51.0 s | 22.8 s (2.24x) | 45.4 s (1.12x) | 7.27 s (7.02x) |

**64³ breakdown**

| | Analysis | Factorization | Solve(s) | Total |
|---|---|---|---|---|
| FEBio | (all in linear solver: 76.5 s) | | | 77.6 s |
| CPU FP64 | 2.20 s | 47.1 s | 1.40 s | 51.0 s |
| CPU mixed | 2.22 s | 18.8 s | 1.50 s | 22.8 s |
| GPU FP64 | 4.45 s | 40.7 s | 0.06 s | 45.4 s |
| GPU mixed | 4.44 s | 2.60 s | 0.09 s | 7.27 s |

## Main findings

- FEBio's CG time is fully explained by a mirror of its storage (symmetric half CSC),
  MKL handle per product, RCI `dcg` driver and full-DOF system: within 1–2% at 64³–80³.
- Full storage (both triangles) is the main CPU CG gain: in a standalone MKL test at 64³,
  the product took 16.5 ms in FEBio's form, 12.8 ms in full CSR with
  `mkl_sparse_optimize`, 10.6 ms in full 3×3 BSR (`results/mkl_spmv.json`). The RCI
  driver costs about 2 ms per iteration (~12%).
- Keeping prescribed DOFs in the system costs ~14–18% more nonzeros; for MKL DSS at 48³,
  factorization took 9.5 s vs 6.8 s without them. In FEBio the stored zeros come from
  `FEGlobalMatrix::build_flush` allocating all couplings of prescribed DOFs, though
  assembly only sets their diagonal.
- GPU vs CPU: CG is bandwidth-bound and the GPU leads by ~4x at 64³–80³; direct
  factorization is FP64-bound and the A4500's weak FP64 leaves the GPU about even in
  FP64, but 7x ahead with mixed precision (cuDSS FP32 factorization is 16x faster than
  FP64 at 64³).
- Mixed precision helps both devices: ~1.3–1.4x for CG, ~2.2x (CPU) and ~6x (GPU) for
  direct solves at 64³, at the same 1e-10 accuracy.

## Windows notes

- `nvmath-python`'s `multithreading_lib` option crashes the process on Windows; attaching
  cuDSS's threading layer with `cudssSetThreadingLayer` on a handle created outside
  nvmath works (`--cudss-mtlayer`), but crashes on small systems (16³), so it is only
  used above 50,000 equations. cuDSS's analysis remains partly single-threaded.
- `nvmath-python` 1.0.1 needs cuDSS 0.8 (`nvidia-cudss-cu13<0.9`); CuPy needs
  `cupy-cuda13x[ctk]` for its CUDA headers.

## Scripts

| Script | Purpose |
|---|---|
| `febio_compare.py` | CG comparison: CPU mirror of FEBio, CPU optimized and mixed, GPU FP64 and mixed |
| `febio_compare_direct.py` | Direct solvers: MKL DSS (CPU) and cuDSS (GPU), FP64 and mixed precision |
| `febio_cube.py` | Writes and runs the equivalent FEBio models (`cg`, `mkl_dss`, `pardiso`, `boomeramg`) |
| `febio_mirror_cg.py` | Standalone reproduction of FEBio's CG, swapping storage and driver one at a time |
| `mkl_spmv_test.py` | MKL matrix-vector products in FEBio's and alternative storage forms |
| `hex8_numba.py` | Multicore Numba assembly (FP32/FP64, full or reduced system), FP64 residual, block product |
| `fem_solid_benchmark.py`, `fem_solid_mixed.py`, `fem_solid_profile.py` | Earlier CPU/GPU studies on the full system: assembly options, boundary conditions, mixed precision, profiling |

## Reproducing

From `pilots/`, with the package and pilot extras installed plus `numba`, `scipy`,
`mkl`, `sparse-dot-mkl`, `mkl-include`, and for the GPU direct runs `nvmath-python`,
`nvidia-cudss-cu13<0.9` and `cupy-cuda13x[ctk]` (Warp 1.20.0, see Setup). Results are
written to `pilots/outputs/` (ignored by git); the copies used above are in `results/`.

```bash
cd pilots
B=benchmarks/cpu_gpu_febio_comparison

# FEBio models (CG, then MKL DSS); the febio4 path is set at the top of febio_cube.py
python $B/febio_cube.py --sizes 16 32 48 64 80 --threads 24 --linear-solver cg --output outputs/fem_solid/febio_compare_febio.json
python $B/febio_cube.py --sizes 16 32 48 64 --threads 24 --linear-solver mkl_dss --output outputs/fem_solid/febio_compare_direct_febio.json

# FEBio-Warp CG (PYTHONPATH=. so the scripts find warp_febio_pilot)
PYTHONPATH=. python $B/febio_compare.py --sizes 16 32 48 64 80

# FEBio-Warp direct solvers
PYTHONPATH=. python $B/febio_compare_direct.py --sizes 16 32 48 64 \
    --configs cpu_dss_mirror cpu_dss_mirror_mixed cpu_dss_indef cpu_dss_indef_mixed \
              gpu_cudss_sym gpu_cudss_sym_mixed --cudss-mtlayer
```

## Files in `results/`

| File | Contents |
|---|---|
| `febio_compare_febio.json` | FEBio `cg` runs, 16³–80³ |
| `febio_compare.json` | FEBio-Warp CG: CPU mirror (reduced-system version), optimized, mixed; GPU FP64, mixed |
| `febio_compare_mirror_full.json` | CG mirror on FEBio's full-DOF system |
| `febio_compare_direct_febio.json` | FEBio `mkl_dss` runs, 16³–64³ |
| `febio_compare_direct.json` | First direct runs: CPU Cholesky, GPU Cholesky and indefinite (no threading layer), reduced-system mirror |
| `febio_compare_direct_v2.json` | Direct mirror on FEBio's system (FP64, mixed), CPU and GPU Cholesky mixed |
| `febio_compare_direct_indef.json` | CPU indefinite FP64 and mixed; GPU indefinite mixed (no threading layer) |
| `febio_compare_direct_gpu_mt.json` | GPU direct runs with cuDSS's threading layer (used in the tables) |
| `mkl_spmv.json` | MKL matrix-vector products in FEBio's and alternative storage forms, 64³ |
| `febio_mirror_cg_64.json`, `febio_mirror_cg_80.json` | Standalone CG mirror: storage and driver swapped one at a time (reduced system) |
