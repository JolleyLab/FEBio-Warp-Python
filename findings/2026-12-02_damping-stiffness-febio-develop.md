# FEBio develop's mass damping stiffness is the derivative in a dynamic step

**Question.** FEBio's commit `95263fa` makes the mass damping stiffness C gamma/(beta dt) with one
sign for all domains. Does FEBio built with it take the iterations of the derivative of the damping
force (`damping_tangent="exact"`) on the inputs that hold the damping tangent here?

**Answer.** On solids and trusses, yes: the same iterations in every time step, results to 2e-12.
On shells the same iterates; counts differ where a residual is at round-off beside `min_residual`
(1e-20). In a static step FEBio still adds the stiffness (54 iterations against 33).

Total iterations, same time steps throughout:

| Case | FEBio 4.13.0 | Here, `"febio-4.13"` | FEBio `e71ed38` | Here, `"exact"` | Displacement, `"exact"` vs `e71ed38` |
| --- | --- | --- | --- | --- | --- |
| `bk_mass_damping`, 200 steps | 902 | 902 | 416 | 416 | 9.5e-13 |
| `bk_mass_damping_ramped`, 100 | 559 | 559 | 306 | 306 | 6.7e-13 |
| `bk_element_set_loads`, 40 | 280 | 280 | 120 | 120 | 6.6e-13 |
| Suite `dy17`, trusses, BFGS, 1000 | 3,208 | 3,208 | 2,526 | 2,526 | 3e-8 (plot file, single precision) |
| `sh_lee_sacks_pressure`, 100 | 1,397 | 1,400 | 273 | 325 | 2.0e-12 |
| `sh_two_step_pressure`, static + dynamic | 48 + 318 | 48 + 318 | 54 + 157 | 33 + 157 | 1.1e-8 |
| `sh_two_step_held_map`, two dynamic | 171 + 277 | 171 + 277 | 40 + 78 | 40 + 79 | 2.9e-12 |

On the shell patch the convergence norms agree to six digits per iterate; in 54 of 100 steps
FEBio's last residual falls below `min_residual` (1e-20), where this code's stays just above it
(step 60: 2.5e-21 against 1.4e-20). FEBio's results move by 5e-9 to 2e-8 between versions.

**Measured on.**

- Commit: `eae0f82`
- Inputs: the cases above, `references/small_problems` and suite `dy17`
- Device: CPU; GPU not recorded
- Versions: FEBio 4.13.0 at `e4df3f8` and develop at `e71ed38` (GCC 11.5, no MKL, skyline, one
  thread); Warp not recorded

**What would change it.** A change of `FEMassDamping::stiffness` or of the domains'
`BodyForceStiffness` in FEBio; alpha_f below 1 on trusses, where FEBio leaves alpha_f out.

**Where it is used.** `dynamics.md` D4: the derivative is FEBio's value in a dynamic step at
alpha_f = 1; deviations.md, row 1.
