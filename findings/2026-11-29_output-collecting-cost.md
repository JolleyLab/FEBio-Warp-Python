# Cost of collecting every output on the mitral closure

**Question.** What does collecting every output the terms hold, at every kept state, cost on the
open mitral closure, and where should the derived values (element means, principal stresses, right
stretch) be computed?

**Answer.** 9.0 s of a 79 s run for 246 states, against 7.6 s of a 78 s run before the registry:
1.4 s more. As first built, with the right stretch a host eigenvalue problem per integration point,
collecting took 43 s of a 112 s run; moving it and the principal stresses into kernels, with element
means taken on the device before the copy, gave the 9.0 s.

**Measured on.**

- Commit: not recorded
- Inputs: `P2Prolapse_Mitral.feb` (FEBio model repository), 245 steps, smooth contact form, `cudss`
  solve
- Device: Quadro RTX 8000
- Versions: not recorded. Date taken from the output note's header of the registry's first version
  (November 29, 2026); the day of each timing is not recorded separately

**What would change it.** A costly new output variable; a change to the collection path
(`analysis/steps.py`, `collect`) or to the brick domain's output kernels; a much larger model.

**Where it is used.** output.md, section 4 ("Cost of collecting": every kept state collects every
output, asked for or not) and decision O2 (derived values on the device).
