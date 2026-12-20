# The Newton strategy over a restart: carry it, or reform less often

**Question.** Should `equilibrate` (and a continued run) carry the Newton strategy object, with its
factors, from one call to the next, rather than start a new one that reforms?

**Answer.** No. Carrying it saved at most 3 of 49 reformations (10 against 12 on `bk_mass_damping`),
and broke when an adjoint solve between two calls replaced the cuDSS factors it held. The gain is in
`reform_each_time_step` 0: 49 reformations against 223, 38 s against 77 s for three changes.

**Measured on.**

- Commit: not recorded; the note recording it was written at `5ddf11d`
- Inputs: the open mitral closure (FEBio model repository, project 134), base run settled first; three
  changes of the rest lengths of chord set `A1` in a row (+1 %, +2 %, back to +1 %), each by
  `equilibrate`, dynamic, `rest_tol` 1e-3. Full Newton: 388 reformations, 73 s; the input's BFGS
  with `reform_each_time_step` 1: 223, 77 s; with 0: 49, 38 s. The three end within 3e-4 mm
- Device: a Quadro RTX 8000 heavily shared with other work (times compare within this table only)
- Versions: Warp and cuDSS not recorded

**What would change it.** cuDSS factors that a later factorization of the same size does not
replace (solvers held per system rather than per device and size), or an input whose strategy keeps
factors much longer.

**Where it is used.** `restart.md` RS3; `tests/test_equilibrate.py`,
`test_the_strategy_of_the_input_without_a_reformation_each_time_step`.
