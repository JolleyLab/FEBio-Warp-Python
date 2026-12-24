# The smooth contact's R_out rule on beams: no rejection from rotation entries

**Question.** The rule measures every entry of the increment, beam rotations (radians) included. Does that reject steps
that move no point by `R_out`, and does full Newton change it?

**Answer.** No: on a ring frame opening into a tube every rejection had a displacement above `R_out`. Full Newton had
0-7 rejections against 0-9 with BFGS, in 2-4x fewer iterations. A frame released by the `rigid cylinder` tool stalls.

**Measured on.**

- Commit: `0211fb7`, the rule probed in-process; preset `febio_warp`
- Inputs: `ring_in_tube` (`tests/test_ring_in_tube.py`) with smooth contact on after the crimp, `R_out` 0.5; dense: 24
  crowns, struts about 2 long. `wire_over_plate` (`tests/test_beam_contact.py`), smooth: no feasible case rejected
- Device: CPU, Intel Core i9-9940X
- Versions: Warp 1.20.1

| frame, time steps | iterations, full Newton / BFGS | rejections | from rotations |
|---|---|---|---|
| coarse, 30 | 55 / 122 | 0 / 0 | 0 / 0 |
| coarse, 9 | 33 / 120 | 7 / 9 | 0 / 0 |
| dense, 30 | 56 / 147 | 0 / 3 | 0 / 0 |
| dense, 9 | 26 / 108 | 2 / 7 | 0 / 0 |

Rotation entries were 0.12-0.17 of the displacement entries; the end states agree within 3e-10.

**The stall.** The tool is a one-sided penalty, with the wire 0.0011 inside it. A larger retreat in one time step takes
its force and stiffness away together, so the first iterate is the free ring's spring-back (1.62) at every step size
tried. One elastic beam shows the same. The rule exposes the stall and does not cause it: with the rule off, three
attempts end in `max_refs`. Keeping the pressing nodes coupled to the tool in the first iterate removed it in-process
(no failed attempt, the same end state within 1e-13); not built.

**What would change it.** A part that turns by more than `R_out` radians while no node moves by `R_out`. Not measured: a
rigid body beside contact, FEBio's own beam rotation update, a patient-size frame.

**Where it is used.** The held list of [open_questions.md](../docs/design/open_questions.md): leaving rotation entries
out of the rule is dropped. Beside [the valve record](2026-12-23_r-out-rule-reread.md).
