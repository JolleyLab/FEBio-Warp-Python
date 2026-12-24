# The R_out rule and full Newton, measured again: fewer solves, less time on three valves of four

**Question.** Do the counts, the times and the explanation of
[the earlier record](2026-12-23_r-out-rule-quasi-newton.md) hold?

**Answer.** In part. Full Newton (`max_ups` 0) takes 2.3-6.7 times fewer solves than BFGS, failed attempts included. It
saves no time on `Parametric_Mitral` and is 1.2-2.2 times faster on the other three. Stale BFGS directions are the
likely cause of most rejections on those three, not on `Parametric_Mitral`.

**Measured on.**

- Commit: `0211fb7`
- Inputs, preset and solver: as in the earlier record; also `Patient_Mitral` with every truss rest length x1.1
- Device: NVIDIA RTX 6000 Ada; times only from runs that started with the card free
- Versions: Warp 1.20.1, cuDSS 1.0.0.35, nvmath-python 1.1.0, CuPy 14.2.0

Solves are from one run each; the earlier record counted converged attempts only.

| input | solves, BFGS / full | R_out rejections | seconds |
|---|---|---|---|
| Parametric_Mitral | 981 / 429 | 29 / 27 | 11.8 / 11.7 |
| Patient_Mitral | 1913 / 672 | 42 / 6 | 19.1 / 15.5 |
| Parametric_Annular_Dilation | 1702 / 340 | 127 / 12 | 43.3 / 24.9 |
| Parametric_Tricuspid | 5068 / 761 | 1067 / 47 | 50.0 / 23.2 |

- The earlier 27.8 against 15.2 s on `Parametric_Mitral` did not repeat; the reason was not found.
- Reforming once on a breach, and still rejecting, beat full Newton in time on `Parametric_Annular_Dilation` (20.7 s)
  and `Parametric_Mitral` (10.2 s), and lost on the other two.
- Scaling the step gave the fewest failed attempts with BFGS on every input, but on `Parametric_Tricuspid` 12-28
  attempts ended in `max_refs`.
- End states with drawn chords agree within 0.07 mm. At x1.1, full Newton and BFGS settle about 70 leaflet nodes up
  to 0.13 mm apart, the same at the stored end time and at four times it. Each solver repeats its own shape, and the
  tip forces agree within 0.003 %. The cause was not looked at.

**What would change it.** A CPU solver; a trace of the first rejected iterates; a change to the rule or the line
search.

**Where it is used.** [contact_in_run.md](../docs/design/contact_in_run.md), K8; the held list of
[open_questions.md](../docs/design/open_questions.md).
