# cuDSS's symmetric type on two valves: runs 4 to 8 % faster, not adopted

**Question.** Does any cuDSS setting beat the defaults on the valve inputs, with the same answer?

**Answer.** Only the symmetric type (`SYMMETRIC` with the `LOWER` view): the same Newton path, a
factorization 17 to 27 % faster and runs 4 to 8 % faster. No setting changed the analysis, about
60 % of the cuDSS time. Not adopted for runs: the general type is kept for Newton as for the
adjoint, whose matrix is not symmetric; the symmetric type is an option of the solver classes.

**Measured on.**

- Commit: `14c5bd5`
- Inputs: `P2Prolapse_Mitral` and `Parametric_Mitral`, which set `symmetric_stiffness` 1, run to
  the end; their Newton matrices symmetric to round-off and positive definite throughout
- Device: Tesla P100
- Versions: cuDSS 0.8.0.10, nvmath-python 1.0.1

**What would change it.** A measurement on cuDSS 1.0 with the scaling and the matching off; a
package built on this one that solves only symmetric matrices.

**Where it is used.** `linear_solve.md` L3, and "The symmetric type" in section 6.
