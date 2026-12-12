# FEBio on SCI hardware: data-center GPU vs best CPU (nonlinear), 2026-12-10

All values are FEBio total run times for the 48³ cube (353k equations, neo-Hookean, 10 load steps to 50% stretch, 30 Newton iterations). Every run matches the desktop CPU double-precision answer: about 1e-15 mm in double, and 4.8e-7 mm in single or full Newton (the plot file's float32 rounding).

| 48³ nonlinear | Best CPU: EPYC 9755, 64 threads | A800 GPU (+16 host cores) | H200 GPU (+14 host cores) | A800 vs CPU | H200 vs CPU |
|---|---|---|---|---|---|
| BFGS, double | 24.5 s | 9.6 s | 6.2 s | 2.6x | 4.0x |
| Full Newton, double | 56.0 s | 22.4 s | 13.1 s | 2.5x | 4.3x |
| BFGS, single | 15.6 s | 8.6 s | 5.8 s | 1.8x | 2.7x |
| Full Newton, single | 34.7 s | 19.4 s | 11.9 s | 1.8x | 2.9x |
| Desktop Xeon w7-2495X, double (BFGS / Newton) | 113.1 / 276.7 s | | | | |

Per factorization (derived from full Newton minus BFGS, / 20):

| 48³ | EPYC 9755 (64 threads) | A800 | H200 | A800 vs CPU | H200 vs CPU |
|---|---|---|---|---|---|
| Double | 1.50 s | 0.62 s | 0.35 s | 2.4x | 4.3x |
| Single | 0.88 s | 0.53 s | 0.31 s | 1.7x | 2.9x |

- A data-center GPU is 2.5–4.3x faster than the best CPU node in double precision (against a whole 128-core EPYC 9755), with the same answer: about 2.5x on the A800 and 4.0–4.3x on the H200. Against our workstation CPU, the A800 is about 12x faster and the H200 about 18–21x.
- The CPU side is stronger than we thought: FEBio's solver keeps scaling to about 64 threads on the EPYC 9755, unlike the roughly 8-thread plateau on the desktop. The 9755 is 4.6–4.9x faster than the desktop.
- On data-center GPUs, double precision costs little (single is only about 10% faster on the A800 and the H200), so FP64 is the right default there. On workstation GPUs with weak FP64 (A4500), single precision is essential, so recommendations will differ by GPU class.
- FEBio-Warp main also beats the best CPU: 14.2 s BFGS and 34.6 s full Newton on the A800 (1.6–1.7x), and 8.4 s and 19.1 s on the H200 (2.9x). It's still about 1.4–1.5x slower than FEBio GPU because it uses the general (LU) matrix type rather than the symmetric one.

Caveats: one test problem (a neo-Hookean cube, no contact). The A800 job had 16 host cores and the H200 job 14 (the node's per-GPU limit); cuDSS reordering runs on the host. The A800 is preemptible; the H200 (spartacus-12, general-gpu) is usually booked about a day ahead.
Builds: FEBio cuda a42d64dbd + MKL 2024.2; FEBioCUDA 5ec98c7 + local Linux patch; CUDA 12.6.3; cuDSS 0.8.0.
