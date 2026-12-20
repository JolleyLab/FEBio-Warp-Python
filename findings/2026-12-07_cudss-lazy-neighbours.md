# Lazy cuDSS analysis and the neighbour contact pattern: 0.76 to 0.87 of the time on valves, 0.43 on project 152

**Question.** How much time do the lazy analysis (`"cudss-lazy"`) and the wider contact pattern
(`contact_pattern="neighbours"`) save against `"cudss"`, with the same solves?

**Answer.** Valve closures with smooth contact ran in 0.76 to 0.87 of the time with the lazy
analysis (they have no edge contact, so the pattern option does not apply). The baseline of model
repository project 152 ran in 0.43 of the time with both, with 99 analyses in place of 1,088. Every
row had the steps and iterations of `"cudss"` and the end state to 1e-8 or better.

| Input | `"cudss"` | Lazy | Lazy + neighbours |
| --- | --- | --- | --- |
| `P2Prolapse_Mitral` (project 134), `Parametric_Mitral` (project 153) | 1 | 0.76 to 0.87 | — |
| Project 152 baseline, 30 time steps of step 2 from a converged state | 254.8 s | 0.60 | 94.0 s (0.37) |
| Project 152 baseline, the whole run | 2,034 s, 1,088 analyses | | 880 s (0.43), 99 analyses |
| The same, frame remeshed at 0.5 and 0.25 mm, closest-point edge contact | 1,187 and 1,232 s | | 0.40 and 0.48 |

What remains with both is the factorization, about half of the run, and analyses forced by a median
of 10 to 16 nonzero blocks outside the pattern, of about 1.2 million.

**Measured on.**

- Commit: the policies applied as patches before `6a872e6`, which added them to the library
- Inputs: as in the table; `"cudss"` in the same batch
- Device: Tesla P100 (the valves also on a Quadro RTX 8000)
- Versions: cuDSS 0.8.0.10, nvmath-python 1.0.1

**What would change it.** A cuDSS release that analyses faster or updates an analysis; inputs whose
contact presses on most listed pairs.

**Where it is used.** The linear presets `fp64-lazy`, `fp32-copy-fp64-refine` and
`fp32-copy-fp64-auto` (`analysis/choices.py`); `linear_solve.md`, section 6, "Lazy analysis and
the neighbour pattern".
