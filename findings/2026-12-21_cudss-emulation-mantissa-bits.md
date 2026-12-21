# cuDSS's FP64 emulation: the mantissa bit count buys no time

**Question.** Does an `EMULATION_MANTISSA_BIT_COUNT` below 53 trade accuracy for speed usefully?

**Answer.** No. The setting acts through the slice count ⌊bits/8⌋ + 1. Each slice removed costs
about 10² (50 to 400×) in unrefined row-wise backward error, while the factorization time moves
under 1 %: 0.88× native LDLᵀ at 2 to 7 slices on Dilation_Mitral, against 0.40× for FP32 factors.

| Dilation_Mitral | Factorization vs native | Row-wise error, unrefined / 1 refinement | Parametric_Mitral, unrefined |
| --- | --- | --- | --- |
| native LDLᵀ | 1.00 | 4.7e-16 / 2.6e-16 | 4.1e-16 |
| emulated, 7 slices (48 to 55 bits) | 0.88 | 7.6e-16 / 2.6e-16 | 4.5e-16 |
| 6 slices (40 to 47) | 0.88 | 8.7e-14 / 2.6e-16 | 2.5e-14 |
| 5 slices (32 to 39) | 0.88 | 1.9e-11 / 2.6e-16 | 6.2e-12 |
| 4 slices (24 to 31) | 0.88 | 4.4e-9 / 2.7e-16 | 1.0e-9 |
| 3 slices (20) | 0.88 | 1.8e-6 / 8.0e-12 | 1.4e-7 |
| 2 slices (8) | 0.88 | 1.6e-4 / 3.2e-7 | 1.8e-5 |
| FP32 LDLᵀ | 0.40 | 2.5e-7 / 3.6e-12 | 2.2e-7 |

Pivot `NONE` timed as `AUTO`. Emulated LU was 0.96 to 0.98× native LU. A native LDLᵀ
factorization took 16.6 ms on Dilation (Parametric 10.5 ms, emulated 0.90 to 0.91×); a Dilation
run's 465 take about 8 s of 44, so emulation would save about 1 s. Where the FP64 solution is
exactly zero, emulation returns about 4e-307 at every bit count, failing the row-wise test (10 of
36 Dilation solves, refined or not). The Quadro RTX 8000 and the H100 ignore the setting (cuDSS
logs "Ignore emulation").

**Measured on.**

- Commit: `bb9d598`
- Inputs: six FP64 tangents each of Dilation_Mitral and Parametric_Mitral, spread over a run to the
  end (`measure_newton.py`, `"cudss"`, `febio_warp` preset), scaled as cuDSS is given them; FP64 LU
  references; three right-hand sides; median of 10 factorizations, two rounds; zero rows left out
  of the errors; slice counts from cuDSS's log
- Device: RTX 6000 Ada, idle
- Versions: cuDSS 1.0.0.35, nvmath-python 1.1.0, Warp 1.20.1, CuPy 14.2.0

**What would change it.** A cuDSS release where time falls with the slice count; larger tangents.

**Where it is used.** `EMULATION_MANTISSA_BIT_COUNT` stays at 0 (off) in `cudss.SETTINGS`; no
preset uses emulation.
