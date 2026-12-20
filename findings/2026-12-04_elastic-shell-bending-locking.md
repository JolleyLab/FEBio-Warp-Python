# Bending of `elastic-shell`: locking follows h / t, and the two-face factor remains

**Question.** On the closed-form grid, tri3 and quad4 `elastic-shell` in bending are far below
Kirchhoff's deflection. Is that the triangle, the ratio of mesh edge to thickness, or the shell's
two-face kinematics?

**Answer.** Locking follows h / t, not the shape: the thin cantilever (t = 0.1) refined to
h = 0.125 gives 0.567 of Kirchhoff on tri3 and 0.564 on quad4. Without locking a bent
`elastic-shell` stays at (1 - 2v) / (1 - v)^2 of Kirchhoff: the thick cantilever (t = 1) at
h = 0.125 gives 0.820 at v = 0.3 (factor 0.816) and 0.997 at v = 0 (closed form with shear 1.009
and 1.006).

Ratios to the closed form that no test asserts (FEBio and FEBio-Warp alike; mesh edge 1.0 / 0.5;
quad4 `elastic-shell` bending is in `TABLE` of `tests/test_shell_eas_ans.py`):

| Case | t = 0.1 | t = 0.3 | t = 1.0 |
| --- | --- | --- | --- |
| Cantilever, tri3 | 0.031 / 0.106 | 0.212 / 0.467 | 0.656 / 0.772 |
| Clamped plate, tri3 | 0.025 / 0.091 | 0.179 / 0.426 | 0.641 / 0.792 |
| Plate, midsurface pin, tri3 | 0.022 / 0.080 | 0.158 / 0.388 | 0.592 / 0.765 |
| Hencky, rim clamped, tri3; quad4 | 0.979 / 0.993; 0.975 / 0.991 | 0.968 / 0.980; 0.965 / 0.979 | none |
| Hencky, front-face pin, tri3; quad4 | 0.994 / 0.991; 0.992 / 0.991 | 0.960 / 0.964; 0.958 / 0.963 | none |

**Measured on.**

- Commit: `9e2cefa`
- Inputs: the stored `sh_cf_*` grid of `references/small_problems`; `sh_cf_cantilever_*` refined to
  h = 0.125, not stored and run in FEBio-Warp only
- Device: not recorded
- Versions: Warp 1.19.0; FEBio 4.13.0 at `e4df3f8` for the stored grid it extends

**What would change it.** A shell formulation with a thickness strain that varies through the
thickness (FEBio's `elastic-shell-eas`), or a change of the two-face interpolation in
`FESSIShellDomain`.

**Where it is used.** Option (c) of `elements.md E8` (stay on `elastic-shell` with h at or below
t, at 0.82 of Kirchhoff) and the reading of `elements.md`, section 6, "Shells against closed
forms".
