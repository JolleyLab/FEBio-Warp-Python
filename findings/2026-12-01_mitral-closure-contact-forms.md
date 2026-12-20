# The open mitral closure under each contact form and step rule

**Question.** Which contact form and settings close the open mitral input, and does the step rule
(no node farther than `R_out` in one iterate) help FEBio's form of the law?

**Answer.** The smooth form with the exact material tangent completes in 58 s. FEBio's form of
the law of 4.13.0 stops in five of eight combinations, four near time 0.0135, as FEBio 4.13.0
itself does, and a fifth at 0.0069, the defaults among them; the step rule does not decide which complete. So the step rule is off
for FEBio's forms, and the preset of this code takes the smooth form.

**Measured on.**

- Commit: not recorded; the note recording it was written at `a43e724`
- Inputs: `P2Prolapse_Mitral.feb` (FEBio model repository project 134), to time 0.02; BFGS as the
  input asks; FEBio 4.13.0 on a copy with `laugon` written as 0
- Device: this code on one Tesla P100 with the `cudss` solve; FEBio 4.13.0 (`e4df3f8`) on two Intel
  Xeon Silver 4110, MKL Pardiso, 8 threads
- Versions: Warp and cuDSS not recorded

**Results.**

| Contact form | `tangent_scale` | Step rule | Outcome | Iterations | Wall, s |
| --- | --- | --- | --- | --- | --- |
| FEBio 4.13.0 itself | 10 | none | stops at 0.0135 | 7,098 | 2,631 |
| Smooth | not applied | on | completes | 1,559 | 58 |
| Smooth | 10 | on | completes | 4,660 | 103 |
| FEBio's | not applied | off | completes, 16 states with crossings | 15,997 | 841 |
| FEBio's | 10 | on | completes, 15 states with crossings | 16,152 | 602 |
| FEBio's | not applied | on | stops at 0.0138 | | 317 |
| FEBio's | 10 | off | stops at 0.0136 | | 249 |

With the damping tangent of 4.13.0 it completed once (rule on) and stopped twice; with full
Newton it stopped at 0.0069. The smooth form ends with a contact area of 74.0 where
FEBio's form has 91.6 to 91.8.

**What would change it.** A closure input that FEBio completes, or a change of the line search or
of the quasi-Newton update.

**Where it is used.** `contact_step_limit` (deviations.md, row 6); `contact="smooth"` in
`--preset febio_warp`; `contact_in_run.md`, section 4 and K8.
