# The augmented Lagrangian on the public FINESSE valves

**Question.** Should the shape enforcement of the three public FINESSE inputs (FEBio model repository,
project 137) use `sliding-elastic` by augmented Lagrangian (`laugon` 1) in place of its penalty form?

**Answer.** No. With `smooth_aug` 1 the run is the penalty run (on shells every multiplier is zero).
With `smooth_aug` 0 the runs diverge after the penalty switches on, in FEBio as here. With `gaptol`
a run cannot proceed: the gap tolerance cannot be met while the penalty curve is zero.

**Measured on.**

- Commit: not recorded (the augmented term as merged in `868e979`)
- Inputs: `FINESSE_HLHS.feb`, `FINESSE_Mitral.feb`, `FINESSE_CAVC.feb` with `laugon` 1, each variant
  above; not stored in the repository
- Device: not recorded
- Versions: FEBio 4.13.0 at `e4df3f8`, built with MKL Pardiso

**What would change it.** A different schedule of the penalty (augmenting only once it is on), an
input written for the augmented form, or augmentation outside every time step of a dynamic run.
FINESSE needs manual adjustment of each input, so these runs are not a benchmark of the method.

**Where it is used.** The penalty form stays the form for the FINESSE valves, and the augmented
form stays FEBio's feature, checked on small cases (`shape_enforcement.md`, sections 1 and 5;
`tests/test_sliding_elastic_auglag.py` has the small cases, including a dynamic one where both codes
fail at the same time step).
