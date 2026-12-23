# The smooth contact's R_out rule and BFGS: overshoot, and full Newton on the GPU

**Question.** Why do smooth-contact valve closures fail most attempts on the R_out step rule, and what removes it?

**Answer.** After an abrupt stiffness change (a tension-only truss going taut, contact starting), a BFGS direction
still carries the old tangent and moves a node far beyond `R_out`. The rule rejects the step. Full Newton
(`max_ups 0`) took 2-5x fewer iterations on four public valves, 1.2-2.4x less time, the same end state within
0.045 mm.

**Measured on.**

- Commit: `0211fb7`
- Inputs: `Parametric_Mitral.feb`, `Parametric_Tricuspid.feb`, `Parametric_Annular_Dilation.feb`,
  `Patient_Mitral.feb` of user project 153, as published but `rhoi` 0; preset `febio_warp` with
  `trusses="tension-only"`; `linear_solver="cudss-lazy"`. Rule variants: a copy of `_solve_step` patched in-process
  (`solvers/nonlinear/newton.py`, the `max_move` block)
- Device: NVIDIA RTX 6000 Ada, one run at a time
- Versions: Warp 1.20.1, cuDSS 1.0.0.35, nvmath-python 1.1.0, CuPy 14.2.0

| input | iterations (failed attempts), BFGS `max_ups` 10 | full Newton | wall, BFGS / full |
|---|---|---|---|
| Parametric_Mitral | 932 (29) | 399 (27) | 27.8 / 15.2 s |
| Parametric_Tricuspid | 2389 (1069) | 554 (48) | 55.6 / 23.6 s |
| Parametric_Annular_Dilation | 1440 (132) | 328 (12) | 43.4 / 24.6 s |
| Patient_Mitral | 1750 (42) | 651 (7) | 18.6 / 15.4 s |

Variants of the rule, with BFGS, iterations against full Newton:
- Reform once when a quasi-Newton direction breaks `R_out`, before rejecting: 1.2-3x fewer iterations than today,
  still 1.4-2.5x more than full Newton.
- Scale the step to `R_out` instead of rejecting: scale factors as low as 0.001, stalls ending in `max_refs`.
- Measure on contact-surface rows only, or on every entry: no measurable difference here.

What the code does, read at this commit:
- `_largest_move` takes every entry of the increment, rotations included (radians against a length).
- It does not see prescribed motion of a contact surface.
- After a failed step, the slack-junction note says "a static step is singular" also in a dynamic step, where mass
  holds the nodes.

**What would change it.** A CPU solver where a factorization costs more than a BFGS iteration; beams or rigid
rotations beside contact; a change to the rule or the line search.

**Where it is used.** [contact_in_run.md](../docs/design/contact_in_run.md), K8; the held list of
[open_questions.md](../docs/design/open_questions.md).
