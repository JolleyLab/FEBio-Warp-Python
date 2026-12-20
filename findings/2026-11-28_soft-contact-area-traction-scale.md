# The traction scale of the soft contact area on the mitral closure

**Question.** How much does the soft contact area, a t² / (t_0² + t²) summed over the contact
points, depend on its traction scale t_0 on a closing valve?

**Answer.** By tens of percent. At the end of the closure it is below the reference contact area
by 3 percent at t_0 = 0.01 P, 11 percent at 0.1 P and 45 percent at P (P the transvalvular
pressure, 13.3). A value is meaningful only with its t_0; 0.1 P is proposed (`contact_in_run.md` K10).

**Measured on.**

- Commit: not recorded; first recorded at `4e90897`
- Inputs: the open mitral closure (`P2Prolapse_Mitral.feb`, FEBio model repository project 134),
  the smooth contact form, 248 steps; the measures of `contact/objectives.py` at every converged
  state
- Device: a Quadro RTX 8000 with the `cudss` solve
- Versions: Warp and cuDSS not recorded

**Results.**

| Time | Pairs | Reference contact area | Soft area, 0.01 P | 0.1 P | 0.5 P | P |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0050 | 3,318 | 116.4 | 112.7 | 103.6 | 85.0 | 68.2 |
| 0.0076 | 3,399 | 76.2 | 74.2 | 69.2 | 56.5 | 43.6 |
| 0.0200 | 3,249 | 74.4 | 72.1 | 66.3 | 53.6 | 41.3 |

The leaflets overshoot as they meet: at 0.005 every measure is one and a half to two and a half
times its settled value, so an objective read at one time is read after about 0.0076, or averaged.
At the end the median traction of the points in contact is 1.4 P, a quarter are below 0.66 P and
a tenth below 0.11 P. The soft area at t_0 is close to the area of the points whose traction
exceeds t_0 (66.3 against 67.0 at 0.1 P). A value with its gradient in the displacements took
2.8 ms for the 28,800 contact points.

**What would change it.** Another valve or pressure, a finer mesh, or a choice of t_0 by the
people who read contact areas clinically.

**Where it is used.** `contact_in_run.md` K10 (open).
