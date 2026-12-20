# Forward sweep against the reverse sweep on the mitral closure

**Question.** On a valve closure, what does a forward sweep cost per parameter direction, against
one reverse sweep, and is it worth differencing only the chord term and sharing evaluations?

**Answer.** A fixed 28 s (the tangent, analysis and factorization of each state, as in a reverse
sweep of 29 s) and about 0.2 s per direction; 0.13 s of that was residual differences, which
`local=True` cut fourfold and `share=True` stopped from growing (100 directions: 49,000 evaluations
to 980). The columns agreed with the reverse sweep to 6e-12.

**Measured on.**

- Commit: not recorded
- Inputs: the closure of the open mitral input (FEBio model repository, project 134), 44,646
  unknowns, 245 dynamic steps, smooth contact tier; directions the 100 chord rest lengths; outputs
  every displacement at the end; `examples/valve/closure_jacobian.py`
- Device: a Quadro RTX 8000 shared with other work; one run per figure
- Versions: nvmath-python 1.0.1, cuDSS 0.8.0.10; Warp not recorded

**What would change it.** A shared GPU with less load, truss chords in place of springs, more than
100 directions, or a forward sweep that reuses Newton's factors.

**Where it is used.** `local` and the default `share=True` of the forward sensitivities
(`sensitivity.md` F2, F7); when to use the forward sweep and when the reverse one
(`sensitivity.md`, section 11).
