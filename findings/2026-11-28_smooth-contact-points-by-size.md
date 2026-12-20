# Contact points by facet size in the smooth contact form: spacing R_out

**Question.** Facets of the open mitral input pass through each other during closure with FEBio's
2 x 2 contact points per quad. How fine must the points be, and on which facets?

**Answer.** A sub-lattice at a spacing of at most `R_out` on the quad facets whose longest edge is
more than twice `R_out` (a sixth of them, a fifth more points) removes every crossing, and the run
is no slower. Finer spacings change nothing more and move the result further from FEBio's.

**Measured on.**

- Commit: not recorded; the note recording it was written at `f0eae68`
- Inputs: the open mitral closure (`P2Prolapse_Mitral.feb`, FEBio model repository project 134),
  the smooth form; intersecting facet pairs counted at every converged state
- Device: not recorded (the closure runs of the time were on a Quadro RTX 8000 with the `cudss`
  solve)
- Versions: Warp and cuDSS not recorded

**Results.**

| Largest spacing | Facets refined, of 7,200 | Points | States with crossings | Steps, iterations, time | Stress against FEBio, median |
| --- | --- | --- | --- | --- | --- |
| None (2 x 2) | 0 | 28,800 | 14 of 249 (33 pairs at most) | 248, 857, 78 s | 0.49 % |
| 1.0 `R_out` | 1,171 | 34,655 | 0 of 246 | 245, 814, 70 s | 0.55 % |
| 0.75 `R_out` | 2,726 | 45,272 | 0 of 246 | 245, 808, 72 s | 0.71 % |
| 0.5 `R_out` | 6,063 | 88,736 | 0 of 246 | 245, 792, 75 s | 0.73 % |

The crossings with 2 x 2 points were between opposing leaflets, on the largest facets (longest
edge 1.4 to 1.5, `R_out` 0.5), during the overshoot as the leaflets first meet; they were gone
within 0.0005 of time. FEBio's 4 x 4 rule removes them too, at twice the time. The counts hold
with the exact edge-through-triangle test of `contact/intersections.py`.

**What would change it.** A mesh with facets larger against `R_out`, or tri3 facets, which keep
FEBio's rule.

**Where it is used.** `SMOOTH_POINT_SPACING` in `contact/in_run.py`; `contact_in_run.md`, section
6, "Do facets pass through each other?".
