# Bending of `elastic-shell`: locking follows h / t, and the two-face factor remains

**Question.** On the closed-form grid, tri3 and quad4 `elastic-shell` in bending are far below
Kirchhoff's deflection. Is that the triangle, the ratio of mesh edge to thickness, or the shell's
two-face kinematics?

**Answer.** Locking follows h / t, not the shape: the thin cantilever (t = 0.1) refined to
h = 0.125 gives 0.567 of Kirchhoff on tri3 and 0.564 on quad4. Without locking a bent
`elastic-shell` stays at (1 - 2v) / (1 - v)^2 of Kirchhoff: the thick cantilever (t = 1) at
h = 0.125 gives 0.820 at v = 0.3 (factor 0.816) and 0.997 at v = 0 (closed form with shear 1.009
and 1.006).

**Measured on.**

- Commit: `9e2cefa`
- Inputs: `sh_cf_cantilever_*` of `references/small_problems` refined to h = 0.125, written for the
  measurement and not stored; run in FEBio-Warp only
- Device: not recorded
- Versions: Warp 1.19.0; FEBio 4.13.0 at `e4df3f8` for the stored grid it extends

**What would change it.** A shell formulation with a thickness strain that varies through the
thickness (FEBio's `elastic-shell-eas`), or a change of the two-face interpolation in
`FESSIShellDomain`.

**Where it is used.** Option (c) of `elements.md E8` (stay on `elastic-shell` with h at or below
t, at 0.82 of Kirchhoff) and the reading of `elements.md`, section 6, "Shells against closed
forms".
