# The tangent of the invariant beam: two parts, not a tape

**Question.** Should the tangent of the `invariant-beam` with a fiber section come from a tape over
the whole update, or in two parts: the section tangent through six unit-resultant evaluations, and
the geometric part by twelve reverse passes over the force kernel alone?

**Answer.** Two parts. A linearization of 20 000 elements took 12 ms with the linear section, 21 ms
with 64 fibers and 24 ms with 256; with the whole update on a tape, 260 ms and 990 ms. FEBio's
hand-derived stiffness of its linear beam took 1.2 ms.

**Measured on.**

- Commit: not recorded
- Inputs: 20 000 `invariant-beam` elements, linear and superelastic sections
- Device: Quadro RTX 8000
- Versions: not recorded

**What would change it.** A hand-derived geometric part, which would remove the twelve passes, or a
change in the cost of Warp's reverse passes.

**Where it is used.** `beams.md`, section 12; `InvariantBeamDomain.linearize`, with
`linearize_by_tape` kept as its check.
