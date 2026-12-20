# FEBio's EAS and ANS shells: cost in FEBio, and what a port would need

**Question.** What do FEBio's `elastic-shell-eas` and `elastic-shell-ans` cost against
`elastic-shell`, and what would building them here take?

**Answer.** The same iterations on all three; FEBio's solve time is about 4 to 7 times
`elastic-shell`'s for EAS and 3 to 4.5 times for ANS. A port is estimated at 1,100 to 1,500 lines
and three to four sessions, before any code.

FEBio, one thread, Hencky's membrane pinned on the midsurface, t = 0.3 (84 or 85 iterations):

| Mesh edge | `elastic-shell` | EAS | ANS |
| --- | --- | --- | --- |
| 1.0 | 0.7 s | 5.0 s | 3.2 s |
| 0.5 | 4.6 s | 20.2 s | 13.7 s |

That is FEBio's implementation; it says nothing of what one here would cost.

Estimate (for scale, `brick_domain.py` about 1,050 lines, `three_field_domain.py` about 490): ANS
as a subclass with the collocation and point passes, the convective force and stiffness and the
Cholesky material route, 700 to 900 lines and 400 of tests, one to two sessions; EAS on it, 400 to
600 more and 300 of tests, two sessions.

Safeguards the plan carries: flag a failed 7 x 7 solve of alpha; flag a C~ that is not positive
definite; check `viscoelastic` and prestrain materials at points before the strain route is
trusted; record the excess at t = 1 and the failed coarse thin EAS case as FEBio against the
closed form, not as the port against FEBio.

**Measured on.**

- Commit: `1c81d44`
- Inputs: `sh_cf_hencky_mid_quad4_<domain>_t03_h<10|05>` and the `elastic-shell` case of
  `references/small_problems`
- Device: CPU, model not recorded
- Versions: FEBio 4.13.0 at `e4df3f8`, the pinned build

**What would change it.** Another FEBio build or solver; a port written, which replaces the
estimate.

**Where it is used.** `elements.md E8`, the cost of options (a) and (b).
