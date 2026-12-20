# Index of findings

Newest first. Status is kept here only: `current`, `superseded by <record>` or `retracted`, each
with one line of why. The rule is in [README.md](README.md).

| Date | Finding | Area | Status | Record |
| --- | --- | --- | --- | --- |
| 2026-12-20 | cuDSS's transpose solve in the adjoint: the same gradient (3e-13), no speed-up on the closure's reverse sweep (159 analyses either way); built on a branch, not merged | linear solve, gradients | current | [record](2026-12-20_cudss-transpose-adjoint.md) |
| 2026-12-20 | A Woodbury correction for blocks outside the analysed pattern would remove a third to a half of the closure's analyses and save an estimated 1 to 5 s of 54 s; shelved | linear solve | current | [record](2026-12-20_woodbury-out-of-pattern.md) |
| 2026-12-19 | cuDSS's matching off: analyses in about half the time, valve runs 19 to 23 % faster, every count unchanged; the default since | linear solve | current | [record](2026-12-19_cudss-matching-off.md) |
| 2026-12-19 | FP32 cuDSS factors with one FP64 refinement: 3 to 11 % faster on four applications, same counts; forward error 20 % on a thin shell; "auto" not faster; exploration only | linear solve | current | [record](2026-12-19_cudss-fp32-factors.md) |
| 2026-12-08 | The augmented Lagrangian on the three public FINESSE valves: `smooth_aug` 1 is the penalty run, `smooth_aug` 0 diverges in FEBio too, `gaptol` stalls; the penalty form stays | shape enforcement | current | [record](2026-12-08_finesse-valves-augmented-lagrangian.md) |
| 2026-12-07 | The remeshed project 152 baseline as `invariant-beam` runs to the end with the closest-point edge contact, the bracket line search and a 1 rad rotation cap; 0.5 rad stalls a test bend | beams | current | [record](2026-12-07_beam-preset-project-152.md) |
| 2026-12-07 | Lazy cuDSS analysis: valve closures in 0.76 to 0.87 of the time; with the neighbour contact pattern the project 152 baseline in 0.43, 99 analyses for 1,088 | linear solve | current | [record](2026-12-07_cudss-lazy-neighbours.md) |
| 2026-12-06 | HGO's fiber switch at E = 0, decided by rounding at the reference state, sets the first iterates on distorted blocks; matching FEBio's branch rejected | materials | current | [record](2026-12-06_hgo-fiber-switch-first-iterates.md) |
| 2026-12-06 | Edge-to-surface sliding contact after a failed time step: keeping the failed attempt's facet, as FEBio does, follows FEBio's run on E7; restoring the facet parts at the first retry of the slide | contact | current | [record](2026-12-06_edge-contact-retry-facet.md) |
| 2026-12-04 | FEBio's EAS and ANS shells take `elastic-shell`'s iterations at 3 to 7 times its solve time; a port estimated at 1,100 to 1,500 lines, with its safeguards | elements | current | [record](2026-12-04_eas-ans-shells-in-febio.md) |
| 2026-12-04 | `elastic-shell` bending: locking follows h / t, tri3 and quad4 alike; unlocked, the two-face kinematics give 0.816 of Kirchhoff at v = 0.3 | elements | current | [record](2026-12-04_elastic-shell-bending-locking.md) |
| 2026-12-04 | A suture held three ways on a ring: with the start node free, a prescribed draw, a linear constraint and a node distance hold different things; with it pinned the first two agree to 1e-14 | constraints | current | [record](2026-12-04_suture-forms-on-a-ring.md) |
| 2026-12-04 | cuDSS's symmetric type on two valves: runs 4 to 8 % faster, the same path; not adopted, the general type kept for the adjoint | linear solve | current | [record](2026-12-04_cudss-symmetric-type.md) |
| 2026-12-02 | tet4 on the dedicated kernels assembles 6 to 14 times faster than `warp.fem`; the run gains 3 to 20 percent, as factorization dominates | elements | current | [record](2026-12-02_tet4-routes-timing.md) |
| 2026-12-02 | The `invariant-beam` tangent in two parts, not a tape: 21 ms against 260 ms for 20 000 elements with 64 fibers | beams | current | [record](2026-12-02_invariant-beam-tangent.md) |
| 2026-12-02 | A static time step converged before it starts: its iteration count is round-off | steps | current | [record](2026-12-02_static-step-converged-before-start.md) |
| 2026-12-01 | Mitral closure: the smooth contact form completes in 58 s; FEBio's 4.13.0 form stops in five of eight settings (four near 0.0135, as FEBio does, one at 0.0069); the step rule does not decide it | contact | current | [record](2026-12-01_mitral-closure-contact-forms.md) |
| 2026-11-30 | Solving again on the mitral closure: dynamic `equilibrate` 133 iterations against 1,314; the static method refused by `R_out` | restart | current | [record](2026-11-30_equilibrate-mitral-closure.md) |
| 2026-11-30 | Carrying the Newton strategy over `equilibrate` calls rejected; `reform_each_time_step` 0 gives 49 reformations against 223 | restart | current | [record](2026-11-30_newton-strategy-at-restart.md) |
| 2026-11-30 | An absolute stop level for `equilibrate`'s dynamic method stops after one time step; the rule is relative | restart | current | [record](2026-11-30_equilibrate-stop-rule.md) |
| 2026-11-29 | On the mitral closure the input's BFGS with the exact tangent is fastest (52 s), full Newton 75 s, FEBio's path with `tangent_scale` 10 slowest (93 s); reused factors not faster | linear solve | current | [record](2026-11-29_newton-strategies-gpu.md) |
| 2026-11-29 | Cost of collecting every output on the mitral closure | output | current | [record](2026-11-29_output-collecting-cost.md) |
| 2026-11-28 | Contact points by facet size in the smooth form: a spacing of `R_out` on facets longer than twice `R_out` removes every facet crossing of the mitral closure, at no cost | contact | current | [record](2026-11-28_smooth-contact-points-by-size.md) |
| 2026-11-28 | The smooth form's reference-distance exclusion: 1.5 `R_out`; at `R_out` pairs within one leaflet act; 1.5 to 3 `R_out` give the same mitral closure | contact | current | [record](2026-11-28_smooth-contact-exclusion-distance.md) |
| 2026-11-28 | The soft contact area on the mitral closure moves with its traction scale: 3, 11 and 45 percent below the reference area at t_0 of 0.01 P, 0.1 P and P | contact | current | [record](2026-11-28_soft-contact-area-traction-scale.md) |
| 2026-11-25 | The tangent in one pass with the stress: 89 ms against 191 ms per million HGO points; a dedicated hex8 kernel assembles about four times faster than `warp.fem` | materials, assembly | current | [record](2026-11-25_tangent-one-pass-and-assembly-routes.md) |
| 2026-11-25 | FP32 stress error grows to 1e-2 at a strain of 1e-5, also under rotation: stiff parts at small strain need FP64 | materials | current | [record](2026-11-25_single-precision-small-strain.md) |
| 2026-11-24 | The suite's stored values agree across Linux, macOS and Windows in 446 of 563 problems; 8 differ by more than 1 percent; tolerances are never tighter | verification | current | [record](2026-11-24_suite-platform-agreement.md) |
