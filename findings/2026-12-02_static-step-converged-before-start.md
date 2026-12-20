# A static time step converged before it starts: its iteration count is round-off

**Question.** In a static step after a dynamic one, a time step in which nothing changes (the load
is constant and the mass damping force is frozen) is converged before it starts. Can its iteration
count be compared with FEBio's?

**Answer.** No. The count is decided at the threshold `min_residual` by round-off: on a longer
version of `sh_two_step_dynamic_static`, FEBio took 2 and 1 iterations in two such time steps and
this code 4 and 13, with the same state to 2e-12. The stored input ends where the pressure ramp ends.

**Measured on.**

- Commit: not recorded
- Inputs: a longer version of `sh_two_step_dynamic_static` (Lee-Sacks shell patch, pressure ramp,
  mass damping C = 3000; dynamic, then static), not stored
- Device: CPU and a Tesla P100 (as the other cases of the same measurement; which device gave these
  counts is not recorded)
- Versions: FEBio 4.13.0 at `e4df3f8`; Warp and cuDSS not recorded

**What would change it.** A change of FEBio's convergence test (`FESolidSolver2::Quasin`) or of
this code's, or an input with a load that still changes in the static step.

**Where it is used.** The length of the stored input `sh_two_step_dynamic_static`, whose iteration
counts are compared in every time step (`steps.md`, section 13; `tests/test_static_after_dynamic.py`).
