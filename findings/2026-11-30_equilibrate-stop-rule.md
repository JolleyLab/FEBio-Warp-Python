# The stop rule of equilibrate's dynamic method: relative, not absolute

**Question.** When should the dynamic method of `equilibrate` stop: when the forces of the motion
fall below an absolute level, or when the unbalanced force has fallen by a factor?

**Answer.** By a factor. An absolute level of 1e-3 of the internal forces on the forces of the
motion was met after one time step on the open mitral closure, 98 % of the change away from the
settled state: with mass damping a small unbalanced force moves the model slowly for a long time.

**Measured on.**

- Commit: not recorded; the note recording it was written at `f51615b`
- Inputs: the open mitral closure (FEBio model repository, project 134), smooth contact tier, full
  Newton, cuDSS; rest lengths of chord set `A1` +1 %
- Device: a Quadro RTX 8000 shared with other work
- Versions: Warp and cuDSS not recorded

**What would change it.** A rest test in terms of displacement (how far a state still is from where
it will settle), or a model without mass damping.

**Where it is used.** `rest_tol` of `equilibrate` (analysis/restart.py), the factor by which the
static imbalance must fall; `restart.md`, section 4.
