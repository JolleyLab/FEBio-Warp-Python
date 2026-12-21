# The linear presets on the public mitral inputs, on three GPUs

**Question.** How fast is each linear preset against `fp64` on the public mitral inputs, by GPU?

**Answer.** None changed the run. `fp32-refine1` was fastest on the two GPUs with low FP64 throughput
(1.22 to 1.36×), `fp64-lazy` on the H100 (1.16 to 1.23×); `fp64-lazy` was 1.03 to 1.31× on the other two. The symmetric type alone gained nothing
(0.95 to 1.01×), and `fp32-stagnation-symmetric` was slower than `fp64` on Dilation on every GPU.

Every setting kept fp64's Newton iterations and factorizations (811/167, 1567/315, 1387/465), with
no failed backward error test and an end state within 2e-12 mm of fp64's on the same GPU.

Wall seconds, `fp64` / `fp64-lazy` / `fp32-refine1`:

| GPU | Parametric_Mitral | P2Prolapse_Mitral | Dilation_Mitral |
| --- | --- | --- | --- |
| Quadro RTX 8000 | 15.43 / 12.97* / 12.68 | 39.46 / 38.35 / 30.82 | 54.02 / 48.39 / 43.28 |
| RTX 6000 Ada | 13.78 / 10.55* / 10.43 | 32.61 / 26.94 / 24.02 | 44.48 / 38.94 / 35.41 |
| H100 PCIe | 13.07 / 10.64 / 11.59 | 30.29 / 25.34 / 27.50 | 44.96 / 38.85 / 40.87 |

\* Rerun warm: the first runs (16.34, 14.23 s) compiled CuPy kernels after a `cudss` warm-up.

Speed-up against `fp64` over the three inputs:

| Setting | RTX 8000 | Ada | H100 |
| --- | --- | --- | --- |
| `fp64-lazy` | 1.03-1.19 | 1.14-1.31 | 1.16-1.23 |
| `fp32-refine1` | 1.22-1.28 | 1.26-1.36 | 1.10-1.13 |
| `fp32-auto` | 1.11-1.21 | 1.20-1.27 | 0.99-1.03 |
| symmetric alone | 0.99-1.00 | 1.00-1.01 | 0.95-0.99 |
| symmetric, pivot `NONE` | 1.03-1.05 | 1.03-1.04 | 1.01-1.03 |
| `fp32-stagnation-symmetric` | 0.95-1.14 | 0.91-1.18 | 0.84-0.93 |

**Measured on.**

- Commit: not recorded
- Inputs: Parametric_Mitral, P2Prolapse_Mitral and Dilation_Mitral of `examples/`, to the end, with
  `tools/measure_newton.py` and the `febio_warp` physics preset; one warm-up, then one timed run per
  setting (single runs: about 5 % noise), each its own process, idle GPU, 4 CPU cores. Warm up the
  linear solver being timed
- Device: Quadro RTX 8000, RTX 6000 Ada, H100 PCIe
- Versions: cuDSS 1.0.0; Warp and nvmath-python not recorded

**What would change it.** Larger models; another cuDSS release; repeated runs.

**Where it is used.** `LINEAR_PRESET_INFO` of `analysis/choices.py`; "Choosing" of
`docs/solver_options.md`.
