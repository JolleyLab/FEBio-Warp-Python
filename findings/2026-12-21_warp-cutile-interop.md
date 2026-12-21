# Warp's cuTile interop: not adopted; Warp's own kernel was faster

**Question.** Would `warp.experimental.cutile` (cuTile Python, called with Warp functions) speed up
any kernel of a valve run?

**Answer.** Not now. cuDSS's analysis and factorization are about half of a run, and the kernels
cuTile could take are a small fraction. On the one candidate prototyped, the row-wise backward error pass
of `cudss.check`, Warp's kernel took 164 µs and cuTile's best 240 µs.

| Kernel, generated shell-like matrix (n 270,000, nnz 7.26 M, FP64) | µs per pass |
| --- | --- |
| Warp, `cudss.py`'s backward error kernel, all counts and maxima | 164 |
| cuTile, 128 rows × 32-wide masked tile, no max reduction | 240 |
| cuTile, 32 × 32 / 64 × 32 / 16 × 64 | 351 / 391 / 711 |

The Warp kernel is memory-bound (about 580 GB/s). cuTile wants a CSR row as a fixed power-of-two
masked tile, which suits dense work, not ragged sparse rows. In a Dilation_Mitral run timed with `--timing`, cuDSS's analysis and factorization took 21.1 of 44.0 s,
and every back-solve with its backward error test 2.2 s.

The tooling (Warp 1.20.1, the `cutile` extra):

- The interop goes one way: a Warp `@wp.func` is exported for cuTile kernels to call; Warp kernels
  cannot call cuTile. A `wp.array` passes into `ct.launch` directly.
- `export_func` needs exactly the CUDA 13.5 `tileiras`.
- With the CUDA 13.5 toolkit packages in the environment, CuPy's runtime-compiled kernels fail to
  compile (cupy-cuda12x and cupy-cuda13x 14.2.0); the cuDSS layer here relies on them.
- Turing (sm_75, the Quadro RTX 8000) is not supported; the RTX 6000 Ada and the H100 are.
- The module is marked experimental and may change or be removed in any release.

**Measured on.**

- Commit: not recorded for the prototype; `bb9d598` for the Dilation run
- Inputs: a generated matrix (quad grid, nine-point node stencil, 3×3 blocks), CUDA events over 50
  passes, first-call compiles (0.3 to 1.4 s) left out; Dilation_Mitral with `measure_newton.py`,
  `"cudss"`, the `febio_warp` preset
- Device: RTX 6000 Ada
- Versions: Warp 1.20.1, cuda-tile 1.9.0, tileiras 13.5, CuPy 14.2.0

**What would change it.** The module leaving experimental status; the CuPy clash resolved; a
kernel-level profile showing a dense hot spot outside cuDSS. Dense element blocks would try Warp's
own `wp.tile_*` first.

**Where it is used.** No change to the code.
