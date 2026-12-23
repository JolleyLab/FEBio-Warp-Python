# A static finish on the mitral closure, after the run has gone on

**Question.** Does a static solve converge on the closure once the run has gone on past its end
time, from how settled a State, and is the adjoint right at the root it finds?

**Answer.** From the end time it fails at its first step (a node would move 3.67 mm; `R_out` 0.5).
From 35 time steps (140 iterations, 2.8 ms) later, 0.48 mm from the root, it converges in 13
iterations, and from every later State tried. All eight solves reach one root within 2.3e-5 mm.
`equilibrium_gradient` there agrees with central differences of the equilibrium to 1e-8 (leaflet
`c1`) and 1.1e-5 (one `A1` rest length) at the best step.

**Measured on.**

- Commit: `a796d938` (package code of `4f5dccc9`)
- Inputs: FEBio model repository project 134, `P2Prolapse_Mitral.feb`; `--preset febio_warp` with
  `nonlinear` "newton"; `dtol` and `etol` 1e-4, FP64 factors. Repeated with the preset's BFGS from
  four of the States: the same outcome. Gradient: mean displacement of the 15 leaflet nodes of
  `A1`, at tight tolerances with `symmetric_stiffness` 0
- Device: a Quadro RTX 8000 shared with other work
- Versions: Warp 1.20.1, cuDSS 1.0.0.35

With the input's symmetrized pressure stiffness Newton converges linearly and is near `max_refs`
15; with `symmetric_stiffness` 0 it takes 6 iterations at `dtol` 1e-6.

**What would change it.** A valve with a soft mode or a second equilibrium near the first, an input
with history, or slack chords that leave a node unheld.

**Where it is used.** `docs/design/stop_at_rest.md`, SR7: state (c), whose static step has an exact pressure stiffness.
